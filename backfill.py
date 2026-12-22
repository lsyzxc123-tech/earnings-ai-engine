# -*- coding: utf-8 -*-
"""Earnings AI 백필 (예선)
2026년 2분기 실적 시즌(AI 학습 기준일 2026년 6월 이후)의 발표를 지금의 챔피언·도전자 기준으로 한꺼번에 채점하고,
5·10·20거래일 성적과 '예선' 판정(도전자 퇴장 / 예선 통과)을 냅니다. 최종 승격은 매일 실행(본선)에서만 합니다.
다시 실행하면 이미 채점한 (발표, 기준) 조합은 건너뛰고 이어서 진행합니다.
"""
import os, io, re, json, time, math, threading, datetime as dt
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import requests
from zoneinfo import ZoneInfo

# ===== 설정 =====
SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT", "")
MODEL = "claude-haiku-5-5"; PRICE_IN, PRICE_OUT = 0.10, 0.50
GEN_MODEL = "claude-sonnet-5-5"; GEN_PRICE_IN, GEN_PRICE_OUT = 2.0, 10.0
START, END = dt.date(2026, 7, 15), dt.date(2026, 9, 18)   # 학습 기준일(2026-06) 이후 + 20거래일 완료분
import runbudget  # noqa: E402
BUDGET_USD = runbudget.usd("BACKFILL_BUDGET", "4.0")  # 이번 실행 API 예산 상한
HORIZONS = [5, 10, 20]                                  # 공식 판정은 20거래일
import corecfg
_K = corecfg.params('backfill')
MIN_PAIRED, MARGIN = _K["MIN_PAIRED"], _K["MARGIN"]
THREADS = 4
MAX_CHARS = 40000
BASE, REPORTS = os.environ.get("EAI_DATA_DIR", "data"), os.environ.get("EAI_REPORT_DIR", "reports")
os.makedirs(BASE, exist_ok=True); os.makedirs(REPORTS, exist_ok=True)
P_STATE, P_LOG, P_BF = f"{BASE}/state.json", f"{BASE}/changelog.md", f"{BASE}/backfill_scores.csv"
ET, KST = ZoneInfo("America/New_York"), ZoneInfo("Asia/Seoul")
now_et = dt.datetime.now(ET); today = dt.datetime.now(KST).strftime("%Y-%m-%d")

assert SEC_USER_AGENT.isascii() and "@" in SEC_USER_AGENT, "⚠️ SEC_USER_AGENT(영문 이름 + 이메일)가 필요합니다"
API_KEY = os.environ.get("ANTHROPIC_API_KEY"); assert API_KEY, "⚠️ ANTHROPIC_API_KEY가 없습니다"
assert os.path.exists(P_STATE), "⚠️ data/state.json이 없습니다. 매일 실행(earnings_ai.py)을 먼저 한 번 돌려주세요"
STATE = json.load(open(P_STATE, encoding="utf-8"))
assert "challengers" in STATE, "⚠️ 기준 경쟁이 아직 시작되지 않았습니다. 새 earnings_ai.py로 매일 실행을 먼저 한 번 돌려주세요"
def save_state():
    json.dump(STATE, open(P_STATE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

BCOLS = ["accession", "ticker", "accepted_et", "entry_date", "rid", "score", "confidence", "guidance", "growth",
         "rationale", "doc", "cost_usd", "scored_kst"]
bf = pd.read_csv(P_BF) if os.path.exists(P_BF) else pd.DataFrame(columns=BCOLS)
champ_id = f"v{STATE['rubric_ver']}"
RUBRICS = {champ_id: STATE["rubrics"][str(STATE["rubric_ver"])]} | {c["id"]: c["rubric"] for c in STATE["challengers"]}
print(f"🧪 백필 예선 | 기간 {START} ~ {END} | 기준: {', '.join(RUBRICS)} | 예산 ${BUDGET_USD:.2f}")

# ===== SEC =====
SEC = requests.Session(); SEC.headers.update({"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"})
_sec_lock = threading.Lock()
def sec_get(url, as_json=False):
    for k in range(3):
        with _sec_lock:
            r = SEC.get(url, timeout=20); time.sleep(0.12)
        if r.status_code == 200:
            return r.json() if as_json else r.text
        if r.status_code == 403 and k == 0:
            break
        time.sleep(1 + k)
    raise RuntimeError(f"SEC 응답 {r.status_code}: {r.text[:120].strip()}")

def get_universe():
    html = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                        headers={"User-Agent": "Mozilla/5.0"}, timeout=20).text
    tb = [t for t in pd.read_html(io.StringIO(html)) if "Symbol" in t.columns][0]
    return {str(c).zfill(10): str(s).replace(".", "-") for s, c in zip(tb["Symbol"], tb["CIK"])}

def filings_in_range(cik, tk):
    js = sec_get(f"https://data.sec.gov/submissions/CIK{cik}.json", as_json=True)
    blocks = [js["filings"]["recent"]]
    oldest = min(blocks[0]["filingDate"]) if blocks[0]["filingDate"] else "9999"
    if oldest > str(START):                                # 공시가 많은 회사는 오래된 기록이 별도 파일에 있음
        for fmeta in js["filings"].get("files", []):
            if fmeta.get("filingTo", "") >= str(START):
                blocks.append(sec_get(f"https://data.sec.gov/submissions/{fmeta['name']}", as_json=True))
    out = []
    for rec in blocks:
        for form, items, acc, acc_dt, doc in zip(rec["form"], rec.get("items", [""] * len(rec["form"])), rec["accessionNumber"],
                                                 rec["acceptanceDateTime"], rec["primaryDocument"]):
            if form != "8-K" or "2.02" not in str(items):
                continue
            t = pd.Timestamp(acc_dt[:19])
            if START <= t.date() <= END:
                out.append({"accession": acc, "ticker": tk, "cik": cik, "accepted": t, "primary": doc})
    return out

def entry_date_for(t):
    d = t.date()
    if t.weekday() < 5 and t.time() < dt.time(9, 30):
        return d
    d += dt.timedelta(days=1)
    while d.weekday() >= 5:
        d += dt.timedelta(days=1)
    return d

import warnings
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
def find_exhibit(f, base):
    try:
        page = sec_get(f"{base}/{f['accession']}-index.htm")
        for tb in pd.read_html(io.StringIO(page)):
            cols = [str(c).strip().lower() for c in tb.columns]
            if "type" in cols and "document" in cols:
                tb.columns = cols
                t = tb["type"].astype(str).str.upper().str.strip()
                ex = tb[t.str.startswith("EX-99")].assign(_p=~t[t.str.startswith("EX-99")].str.startswith("EX-99.1"))
                ex = ex[ex["document"].astype(str).str.lower().str.contains(r"\.(?:htm|html|txt)")]
                if len(ex):
                    return str(ex.sort_values("_p").iloc[0]["document"]).split()[0]
    except Exception:
        pass
    try:
        names = [it["name"] for it in sec_get(f"{base}/index.json", as_json=True)["directory"]["item"]]
        ex = [n for n in names if re.search(r"(ex|exhibit|dex)[-_]?99|99[-_.]?0?1|earnings|release", n, re.I)
              and n.lower().endswith((".htm", ".html", ".txt")) and n != f["primary"]]
        ex.sort(key=lambda n: (not re.search(r"99[-_.]?0?1", n), n))
        if ex:
            return ex[0]
    except Exception:
        pass
    return None

FIN_WORDS = r"revenue|net income|net sales|earnings per|diluted|operating income|net interest income|gross margin|guidance|outlook"
def fetch_release(f):
    base = f"https://www.sec.gov/Archives/edgar/data/{int(f['cik'])}/{f['accession'].replace('-', '')}"
    doc = find_exhibit(f, base)
    if not doc:
        return None, "보도자료 없음"
    text = re.sub(r"\s+", " ", BeautifulSoup(sec_get(f"{base}/{doc}"), "lxml").get_text(" ")).strip()
    hits = len(re.findall(FIN_WORDS, text[:MAX_CHARS], re.I))
    if len(text) < 3000 or hits < 5:
        return None, "실적 내용 부족"
    return text[:MAX_CHARS], doc

# ===== Claude =====
import anthropic
CLIENT = anthropic.Anthropic(api_key=API_KEY, max_retries=5)
SPENT, _cost_lock = [0.0], threading.Lock()
_tl = threading.local()  # 스레드별 이번 채점 비용 (행별 cost_usd 가 다른 스레드 호출을 더하지 않게)
OUT_FMT = corecfg.prompt("backfill.OUT_FMT")
def parse_json(s):
    s = s.replace("```json", "").replace("```", "")
    return json.loads(s[s.find("{"): s.rfind("}") + 1])
def call_claude(system, user, max_tokens, model, pin, pout):
    resp = CLIENT.messages.create(model=model, max_tokens=max_tokens, system=system, messages=[{"role": "user", "content": user}])
    with _cost_lock:
        c = (resp.usage.input_tokens * pin + resp.usage.output_tokens * pout) / 1e6
        SPENT[0] += c
    _tl.cost = getattr(_tl, "cost", 0.0) + c
    return resp, "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
def score(ticker, text, rubric):
    user = f"종목: {ticker}\n\n[실적 발표문]\n{text}"
    for attempt in range(2):
        p = user if attempt == 0 else user + "\n\n위 발표문을 채점해 지정된 형식의 JSON 한 줄만 출력하라. 다른 말은 쓰지 마라."
        resp, txt = call_claude(rubric + OUT_FMT, p, 4000, MODEL, PRICE_IN, PRICE_OUT)
        if "{" in txt:
            try:
                o = parse_json(txt)
                o["score"] = int(np.clip(int(o.get("score", 0)), -5, 5)); o["confidence"] = int(np.clip(int(o.get("confidence", 1)), 1, 5))
                return o
            except Exception:
                pass
    raise ValueError("JSON 없음")

# ===== 1. 발표 찾기 =====
universe = get_universe()
print(f"🔎 S&P 500 {len(universe)}개사의 {START}~{END} 실적 발표 검색...")
filings, fails = [], 0
for i, (cik, tk) in enumerate(universe.items()):
    if i % 100 == 0:
        print(f"   {i}/{len(universe)} (실패 {fails})")
    try:
        filings += filings_in_range(cik, tk)
    except Exception:
        fails += 1
    if i == 20 and fails >= 15:
        raise RuntimeError("SEC 요청이 거의 모두 실패합니다")
done_pairs = set(zip(bf["accession"], bf["rid"])) if len(bf) else set()
todo = [f for f in filings if any((f["accession"], r) not in done_pairs for r in RUBRICS)]
print(f"   발표 {len(filings)}건 | 아직 채점이 남은 발표 {len(todo)}건 | SEC 실패 {fails}건")

# ===== 2. 채점 (예산 상한 내, 병렬) =====
new_rows, lock_rows, skipped = [], threading.Lock(), [0]
def work(f):
    if SPENT[0] >= BUDGET_USD:
        return "budget"
    text, doc = fetch_release(f)
    if text is None:
        skipped[0] += 1; return "skip"
    for rid, rub in RUBRICS.items():
        if (f["accession"], rid) in done_pairs or SPENT[0] >= BUDGET_USD:
            continue
        _tl.cost = 0.0
        try:
            o = score(f["ticker"], text, rub)
        except Exception:
            continue
        with lock_rows:
            new_rows.append({"accession": f["accession"], "ticker": f["ticker"], "accepted_et": f["accepted"].strftime("%Y-%m-%d %H:%M"),
                             "entry_date": str(entry_date_for(f["accepted"])), "rid": rid, "score": o["score"], "confidence": o["confidence"],
                             "guidance": o.get("guidance", ""), "growth": o.get("growth", ""), "rationale": o.get("rationale", ""),
                             "doc": doc, "cost_usd": round(_tl.cost, 4), "scored_kst": dt.datetime.now(KST).strftime("%Y-%m-%d %H:%M")})
    return "ok"

def flush():
    global bf
    with lock_rows:
        if new_rows:
            bf = pd.concat([bf, pd.DataFrame(new_rows, columns=BCOLS)], ignore_index=True) if len(bf) else pd.DataFrame(new_rows, columns=BCOLS)
            new_rows.clear()
            bf.to_csv(P_BF, index=False)

stopped = False
with ThreadPoolExecutor(THREADS) as ex:
    futs = [ex.submit(work, f) for f in todo]
    for k, fu in enumerate(as_completed(futs), 1):
        try:
            if fu.result() == "budget":
                stopped = True
        except Exception:
            pass
        if k % 25 == 0:
            flush(); print(f"   채점 {k}/{len(todo)} | 사용 ${SPENT[0]:.2f} / ${BUDGET_USD:.2f}")
flush()
STATE["total_cost"] = round(STATE.get("total_cost", 0) + SPENT[0], 4); save_state()
print(f"💰 이번 백필 비용 ${SPENT[0]:.2f} | 건너뜀(보도자료 없음 등) {skipped[0]}건" + (" | ⚠️ 예산 도달로 중단 → 다시 실행하면 이어서 진행" if stopped else ""))

# ===== 3. 성적 계산 (5·10·20거래일, SPY 대비) =====
import yfinance as yf
tks = sorted(set(bf["ticker"]) | {"SPY"})
raw = yf.download(tks, start="2026-07-01", interval="1d", group_by="ticker", auto_adjust=True, progress=False)
px = {t: raw[t].dropna(how="all") for t in tks if t in raw.columns.get_level_values(0)}
if (now_et.hour, now_et.minute) < (16, 30):
    px = {t: d[d.index.date < now_et.date()] for t, d in px.items()}
spy = px["SPY"]
def excess(t, ed, h):
    d = px.get(t)
    if d is None or d.empty:
        return np.nan
    p, sp = d.index.searchsorted(pd.Timestamp(ed)), spy.index.searchsorted(pd.Timestamp(ed))
    if p + h - 1 >= len(d) or sp + h - 1 >= len(spy):
        return np.nan
    return round(((d["Close"].iloc[p + h - 1] / d["Open"].iloc[p]) - (spy["Close"].iloc[sp + h - 1] / spy["Open"].iloc[sp])) * 100, 2)
ev = bf.drop_duplicates("accession")[["accession", "ticker", "entry_date"]].copy()
for h in HORIZONS:
    ev[f"ex{h}"] = [excess(r.ticker, r.entry_date, h) for r in ev.itertuples()]
scored = bf.merge(ev[["accession"] + [f"ex{h}" for h in HORIZONS]], on="accession")

def spear(a, b):
    m = a.notna() & b.notna()
    return a[m].corr(b[m], method="spearman") if m.sum() >= 5 else np.nan
stats = []
for rid in scored["rid"].unique():
    s = scored[scored.rid == rid]
    for h in HORIZONS:
        x = s[s[f"ex{h}"].notna()]
        hi, lo = x[x.score >= 2], x[x.score <= -2]
        stats.append({"기준": rid, "보유일": h, "건수": len(x), "순위상관": round(spear(x["score"], x[f"ex{h}"]), 3),
                      "+2 이상 건수": len(hi), "+2 이상 평균%": round(hi[f"ex{h}"].mean(), 2) if len(hi) else np.nan,
                      "+2 이상 승률%": round((hi[f"ex{h}"] > 0).mean() * 100, 1) if len(hi) else np.nan,
                      "−2 이하 평균%": round(lo[f"ex{h}"].mean(), 2) if len(lo) else np.nan,
                      "상하위 차이%p": round(hi[f"ex{h}"].mean() - lo[f"ex{h}"].mean(), 2) if len(hi) and len(lo) else np.nan})
stats = pd.DataFrame(stats)
print("\n📊 예선 성적 (SPY 대비 초과수익)")
print(stats.to_string(index=False))

# ===== 4. 예선 판정 =====
def log_write(lines):
    with open(P_LOG, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n\n")
    print("\n".join(lines))
kk = scored[scored.rid == champ_id][["accession", "score", "ex20"]].rename(columns={"score": "k"})
quals = []
for ch in list(STATE["challengers"]):
    m = kk.merge(scored[scored.rid == ch["id"]][["accession", "score"]].rename(columns={"score": "c"}), on="accession").dropna(subset=["ex20"])
    n = len(m); rc, rk = spear(m["c"], m["ex20"]), spear(m["k"], m["ex20"])
    if n < MIN_PAIRED or pd.isna(rc) or pd.isna(rk):
        res = "대기"
    elif rk - rc >= MARGIN:
        res = "탈락"
    elif rc - rk >= MARGIN:
        res = "통과"
    else:
        res = "무승부"
    ch["qualifier"] = {"result": res, "n": int(n), "rho_c": None if pd.isna(rc) else round(float(rc), 3),
                       "rho_k": None if pd.isna(rk) else round(float(rk), 3), "date": today}
    quals.append({"도전자": ch["id"], "이름": ch["name"], "예선 결과": res, "같은 발표 건수": n,
                  "도전자 상관(20일)": ch["qualifier"]["rho_c"], "챔피언 상관(20일)": ch["qualifier"]["rho_k"]})
    if res == "탈락":
        STATE["challengers"].remove(ch)
        STATE["retired"].append({"id": ch["id"], "name": ch["name"], "hypothesis": ch["hypothesis"], "created": ch["created"],
                                 "result": "퇴장(예선 탈락)", "ended": str(now_et.date()), "n": int(n), "rho_c": round(float(rc), 3), "rho_k": round(float(rk), 3)})
        log_write([f"## ❌ 도전자 {ch['id']} 예선 탈락 ({today})", f"- **가설**: {ch['hypothesis']}",
                   f"- **근거**: 2분기 백필 같은 발표 {n}건, 20일 순위상관 도전자 {rc:.3f} vs 챔피언 {rk:.3f}",
                   "- 빈 자리에 새 도전자를 설계합니다."])
    elif res == "통과":
        log_write([f"## ✅ 도전자 {ch['id']} 예선 통과 ({today})", f"- **가설**: {ch['hypothesis']}",
                   f"- **근거**: 2분기 백필 같은 발표 {n}건, 20일 순위상관 도전자 {rc:.3f} vs 챔피언 {rk:.3f}",
                   "- 최종 승격은 실시간(본선) 결과로 결정합니다."])
save_state()

# ===== 5. 빈 자리에 새 도전자 (백필 결과를 참고) =====
GENERATOR = corecfg.prompt("backfill.GENERATOR")
new_cids = []
champ_rows = scored[scored.rid == champ_id].dropna(subset=["ex20"])
while len(STATE["challengers"]) < 2 and len(champ_rows) >= 30:
    cid = f"C{STATE['next_cid']}"
    d2 = champ_rows.assign(err=(champ_rows["ex20"] / 5 - champ_rows["score"]).abs()).sort_values("err", ascending=False)
    lines = [f"새 도전자 ID: {cid}", "", "[현재 챔피언 루브릭]", RUBRICS[champ_id], "", "[현재 도전자]"] + \
            [f"- {c['id']} {c['name']}: {c['hypothesis']}" for c in STATE["challengers"]] + ["", "[퇴장한 도전자]"] + \
            [f"- {r['id']} {r['name']} ({r['result']}): {r['hypothesis']}" for r in STATE["retired"]] + \
            ["", "[예선 성적]", stats.to_string(index=False), "", "[챔피언이 크게 틀린 15건 (20일 초과수익)]"]
    for _, r in d2.head(15).iterrows():
        lines.append(f"- {r.ticker}: 점수 {r.score:+d} | 가이던스 {r.guidance} 성장 {r.growth} | 실제 {r.ex20:+.2f}% | 근거: {r.rationale}")
    lines.append("\n[챔피언이 잘 맞힌 10건]")
    for _, r in d2.tail(10).iterrows():
        lines.append(f"- {r.ticker}: 점수 {r.score:+d} | 실제 {r.ex20:+.2f}% | 근거: {r.rationale}")
    s0 = SPENT[0]
    _, txt = call_claude(GENERATOR.replace("{CID}", cid), "\n".join(lines), 8000, GEN_MODEL, GEN_PRICE_IN, GEN_PRICE_OUT)
    STATE["total_cost"] = round(STATE["total_cost"] + SPENT[0] - s0, 4)
    o = parse_json(txt)
    STATE["challengers"].append({"id": cid, "name": o["name"], "hypothesis": o["hypothesis"], "rubric": o["rubric"],
                                 "created": str(now_et.date())})
    STATE["next_cid"] += 1; new_cids.append(cid); save_state()
    log_write([f"## 🆕 새 도전자 {cid} '{o['name']}' 등록 ({today}, 예선 결과 참고)", f"- **가설**: {o['hypothesis']}",
               f"- **메모**: {o.get('memo', '')}", "- 다음 백필 실행에서 이 도전자도 예선을 치릅니다."])

# ===== 6. 엑셀 리포트 =====
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
xlsx = f"{REPORTS}/backfill_{today}.xlsx"
summary = [("기간", f"{START} ~ {END} (2분기 실적 시즌)"), ("발표 수", f"{scored['accession'].nunique()}건"),
           ("이번 비용", f"${SPENT[0]:.2f} (예산 ${BUDGET_USD:.2f})"), ("누적 비용", f"${STATE['total_cost']:.2f}"),
           ("챔피언", champ_id), ("예선 판정", ", ".join(f"{q['도전자']} {q['예선 결과']}" for q in quals) or "-"),
           ("새 도전자", ", ".join(new_cids) or "없음"), ("상태", "예산 도달로 중단됨 → 다시 실행하면 이어서" if stopped else "완료")]
detail = scored.pivot_table(index=["accession", "ticker", "entry_date", "ex5", "ex10", "ex20"], columns="rid", values="score").reset_index()
ch_rat = scored[scored.rid == champ_id][["accession", "rationale"]].rename(columns={"rationale": f"{champ_id} 근거"})
detail = detail.merge(ch_rat, on="accession", how="left").sort_values("entry_date")
log_lines = pd.DataFrame({"변경 메모": open(P_LOG, encoding="utf-8").read().splitlines()}) if os.path.exists(P_LOG) else pd.DataFrame()
with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
    pd.DataFrame(summary, columns=["항목", "값"]).to_excel(xw, sheet_name="요약", index=False)
    stats.to_excel(xw, sheet_name="기준별 성적", index=False)
    pd.DataFrame(quals).to_excel(xw, sheet_name="예선 판정", index=False)
    detail.to_excel(xw, sheet_name="발표별 점수", index=False)
    log_lines.to_excel(xw, sheet_name="변경 메모", index=False)
    for ws in xw.book.worksheets:
        for c in ws[1]:
            c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="1F3864")
        for col in ws.columns:
            ws.column_dimensions[get_column_letter(col[0].column)].width = max(8, min(70, max(len(str(c.value or "")) for c in col) + 2))
        ws.freeze_panes = "A2"
print(f"\n📊 리포트 저장: {xlsx}")
