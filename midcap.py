# -*- coding: utf-8 -*-
"""중형주(S&P 400) 2분기 백필 — 대형주에서 안 되던 것이 중형주에서는 되는가?
미리 정한 가설 (결과를 본 뒤 바꾸지 않음):
  M1 (주 가설): 챔피언 v1 점수와 이후 20거래일 초과수익(MDY 대비)의 순위상관 ≥ 0.10, 시즌 앞·뒤 절반 모두 플러스
  M2 (보조 가설): 발표 직후 반응과 이후 20거래일 초과수익(MDY 대비)의 순위상관 ≥ 0.10, 앞·뒤 절반 모두 플러스
채점은 챔피언 하나만, 예산 상한 내에서. 다시 실행하면 이어서 진행합니다.
"""
import os, io, re, json, time, threading, datetime as dt
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import requests
from zoneinfo import ZoneInfo

SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT", "")
MODEL = "claude-haiku-5-5"; PRICE_IN, PRICE_OUT = 0.10, 0.50
START, END = dt.date(2026, 7, 15), dt.date(2026, 9, 18)
import runbudget  # noqa: E402
BUDGET_USD = runbudget.usd("MIDCAP_BUDGET", "1.0")
BENCH = "MDY"                                   # S&P 400 ETF
HORIZONS = [5, 10, 20]
import corecfg
_K = corecfg.params('midcap')
M_MIN_RHO = _K["M_MIN_RHO"]
THREADS = 4
MAX_CHARS = 40000
BASE, REPORTS = os.environ.get("EAI_DATA_DIR", "data"), os.environ.get("EAI_REPORT_DIR", "reports")
os.makedirs(BASE, exist_ok=True); os.makedirs(REPORTS, exist_ok=True)
P_STATE, P_LOG, P_MID = f"{BASE}/state.json", f"{BASE}/changelog.md", f"{BASE}/midcap_scores.csv"
ET, KST = ZoneInfo("America/New_York"), ZoneInfo("Asia/Seoul")
now_et = dt.datetime.now(ET); today = dt.datetime.now(KST).strftime("%Y-%m-%d")

assert SEC_USER_AGENT.isascii() and "@" in SEC_USER_AGENT, "⚠️ SEC_USER_AGENT(영문 이름 + 이메일)가 필요합니다"
API_KEY = os.environ.get("ANTHROPIC_API_KEY"); assert API_KEY, "⚠️ ANTHROPIC_API_KEY가 없습니다"
STATE = json.load(open(P_STATE, encoding="utf-8"))
RID = "v1"
RUBRIC = STATE["rubrics"]["1"]                  # 사전 등록대로 챔피언 v1 고정
MCOLS = ["accession", "ticker", "accepted_et", "entry_date", "rid", "score", "confidence", "guidance", "growth",
         "rationale", "doc", "cost_usd", "scored_kst"]
mid = pd.read_csv(P_MID) if os.path.exists(P_MID) else pd.DataFrame(columns=MCOLS)
print(f"🧪 중형주 백필 | {START} ~ {END} | 기준 {RID} | 비교 {BENCH} | 예산 ${BUDGET_USD:.2f}")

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
    """S&P 400 종목(위키피디아) + 종목코드→CIK(SEC 공식 목록)"""
    html = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
                        headers={"User-Agent": "Mozilla/5.0"}, timeout=20).text
    tb = [t for t in pd.read_html(io.StringIO(html)) if "Symbol" in t.columns][0]
    syms = [str(s).strip() for s in tb["Symbol"]]
    tick2cik = {v["ticker"].upper(): str(v["cik_str"]).zfill(10)
                for v in sec_get("https://www.sec.gov/files/company_tickers.json", as_json=True).values()}
    out, miss = {}, []
    for s in syms:
        c = tick2cik.get(s.upper()) or tick2cik.get(s.upper().replace(".", "-")) or tick2cik.get(s.upper().replace(".", ""))
        if c:
            out[c] = s.replace(".", "-")
        else:
            miss.append(s)
    print(f"   S&P 400 {len(syms)}종목 중 CIK 확인 {len(out)}개" + (f" (못 찾음: {', '.join(miss[:10])}{' …' if len(miss) > 10 else ''})" if miss else ""))
    return out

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
OUT_FMT = corecfg.prompt("midcap.OUT_FMT")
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
done = set(mid["accession"]) if len(mid) else set()
todo = [f for f in filings if f["accession"] not in done]
print(f"   발표 {len(filings)}건 | 남은 발표 {len(todo)}건 | SEC 실패 {fails}건")

# ===== 2. 채점 =====
new_rows, lock_rows, skipped = [], threading.Lock(), [0]
def work(f):
    if SPENT[0] >= BUDGET_USD:
        return "budget"
    text, doc = fetch_release(f)
    if text is None:
        skipped[0] += 1; return "skip"
    _tl.cost = 0.0
    o = score(f["ticker"], text, RUBRIC)
    with lock_rows:
        new_rows.append({"accession": f["accession"], "ticker": f["ticker"], "accepted_et": f["accepted"].strftime("%Y-%m-%d %H:%M"),
                         "entry_date": str(entry_date_for(f["accepted"])), "rid": RID, "score": o["score"], "confidence": o["confidence"],
                         "guidance": o.get("guidance", ""), "growth": o.get("growth", ""), "rationale": o.get("rationale", ""),
                         "doc": doc, "cost_usd": round(_tl.cost, 4), "scored_kst": dt.datetime.now(KST).strftime("%Y-%m-%d %H:%M")})
    return "ok"
def flush():
    global mid
    with lock_rows:
        if new_rows:
            mid = pd.concat([mid, pd.DataFrame(new_rows, columns=MCOLS)], ignore_index=True) if len(mid) else pd.DataFrame(new_rows, columns=MCOLS)
            new_rows.clear(); mid.to_csv(P_MID, index=False)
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
STATE["total_cost"] = round(STATE.get("total_cost", 0) + SPENT[0], 4)
json.dump(STATE, open(P_STATE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"💰 이번 비용 ${SPENT[0]:.2f} | 건너뜀 {skipped[0]}건" + (" | ⚠️ 예산 도달로 중단 → 다시 실행하면 이어서" if stopped else ""))

# ===== 3. 성적: 점수 → 이후 수익 (M1), 반응 → 이후 수익 (M2) =====
import yfinance as yf
d = mid.drop_duplicates("accession").copy()
d["accepted"] = pd.to_datetime(d["accepted_et"])
tks = sorted(set(d["ticker"]) | {BENCH})
raw = yf.download(tks, start="2026-07-01", interval="1d", group_by="ticker", auto_adjust=True, progress=False)
px = {t: raw[t].dropna(how="all") for t in tks if t in raw.columns.get_level_values(0)}
if (now_et.hour, now_et.minute) < (16, 30):
    px = {t: v[v.index.date < now_et.date()] for t, v in px.items()}
bm = px[BENCH]
rows = []
for r in d.itertuples():
    p = px.get(r.ticker)
    if p is None or p.empty:
        continue
    row = {"accession": r.accession, "ticker": r.ticker, "accepted_et": r.accepted_et, "score": r.score}
    # M1: 진입일 시가 → h거래일째 종가
    e = p.index.searchsorted(pd.Timestamp(r.entry_date)); be = bm.index.searchsorted(pd.Timestamp(r.entry_date))
    for h in HORIZONS:
        ok = e + h - 1 < len(p) and be + h - 1 < len(bm)
        row[f"점수후{h}%"] = round((p["Close"].iloc[e + h - 1] / p["Open"].iloc[e] - bm["Close"].iloc[be + h - 1] / bm["Open"].iloc[be]) * 100, 2) if ok else np.nan
    # M2: 반응일(장 마감 전 접수면 그날, 아니면 다음 거래일) 종가 대비 전일 종가 → 다음 날 시가부터 h거래일
    R = r.accepted.normalize() + (pd.Timedelta(0) if (r.accepted.weekday() < 5 and r.accepted.time() < dt.time(16, 0)) else pd.Timedelta(days=1))
    i = p.index.searchsorted(R)
    j = bm.index.searchsorted(p.index[i]) if i < len(p) else len(bm)
    if 1 <= i < len(p) - 1 and 1 <= j < len(bm) - 1 and bm.index[j] == p.index[i]:
        row["반응%"] = round((p["Close"].iloc[i] / p["Close"].iloc[i - 1] - bm["Close"].iloc[j] / bm["Close"].iloc[j - 1]) * 100, 2)
        for h in HORIZONS:
            ok = i + h < len(p) and j + h < len(bm)
            row[f"반응후{h}%"] = round((p["Close"].iloc[i + h] / p["Open"].iloc[i + 1] - bm["Close"].iloc[j + h] / bm["Open"].iloc[j + 1]) * 100, 2) if ok else np.nan
    rows.append(row)
df = pd.DataFrame(rows)
for c in ["반응%"] + [f"반응후{h}%" for h in HORIZONS]:
    if c not in df.columns:
        df[c] = np.nan

def spear(a, b):
    m = a.notna() & b.notna()
    return float(a[m].rank().corr(b[m].rank())) if m.sum() >= 10 else np.nan
mid_t = df["accepted_et"].sort_values().iloc[len(df) // 2] if len(df) else ""
halves = {"앞 절반": df[df["accepted_et"] < mid_t], "뒤 절반": df[df["accepted_et"] >= mid_t]}
det = []
for h in HORIZONS:
    x = df[df[f"점수후{h}%"].notna()]; hi, lo = x[x.score >= 2], x[x.score <= -2]
    det.append({"보유일": h, "건수": len(x), "M1 순위상관(점수)": round(spear(x["score"], x[f"점수후{h}%"]), 3),
                "+2 이상 평균%": round(hi[f"점수후{h}%"].mean(), 2) if len(hi) else np.nan, "+2 이상 건수": len(hi),
                "−2 이하 평균%": round(lo[f"점수후{h}%"].mean(), 2) if len(lo) else np.nan, "−2 이하 건수": len(lo),
                "M2 순위상관(반응)": round(spear(df["반응%"], df[f"반응후{h}%"]), 3)})
det = pd.DataFrame(det)
hv = pd.DataFrame([{"구간": k, "건수": len(v), "M1 순위상관(20일)": round(spear(v["score"], v["점수후20%"]), 3),
                    "M2 순위상관(20일)": round(spear(v["반응%"], v["반응후20%"]), 3)} for k, v in halves.items()])
m1 = det.loc[det["보유일"] == 20, "M1 순위상관(점수)"].iloc[0]; m2 = det.loc[det["보유일"] == 20, "M2 순위상관(반응)"].iloc[0]
m1_pass = bool(pd.notna(m1) and m1 >= M_MIN_RHO and (hv["M1 순위상관(20일)"] > 0).all())
m2_pass = bool(pd.notna(m2) and m2 >= M_MIN_RHO and (hv["M2 순위상관(20일)"] > 0).all())
verdict = pd.DataFrame([
    {"가설": "M1 중형주에서 AI 점수가 20일 초과수익을 맞힌다", "기준": f"순위상관 ≥ {M_MIN_RHO}, 앞·뒤 절반 모두 플러스",
     "결과": f"{m1:.3f} | 앞 {hv.iloc[0]['M1 순위상관(20일)']:.3f} / 뒤 {hv.iloc[1]['M1 순위상관(20일)']:.3f}", "판정": "✅ 통과" if m1_pass else "❌ 불합격"},
    {"가설": "M2 중형주에서 발표 직후 반응이 20일간 이어진다", "기준": f"순위상관 ≥ {M_MIN_RHO}, 앞·뒤 절반 모두 플러스",
     "결과": f"{m2:.3f} | 앞 {hv.iloc[0]['M2 순위상관(20일)']:.3f} / 뒤 {hv.iloc[1]['M2 순위상관(20일)']:.3f}", "판정": "✅ 통과" if m2_pass else "❌ 불합격"}])
print("\n🏁 판정"); print(verdict.to_string(index=False))
print("\n📊 보유기간별"); print(det.to_string(index=False))
print("\n🔁 견고성"); print(hv.to_string(index=False))

# ===== 4. 저장 =====
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter
xlsx = f"{REPORTS}/midcap_{today}.xlsx"
summary = pd.DataFrame([("기간", f"{START} ~ {END}"), ("발표 수", f"{len(df)}건"), ("비교 기준", BENCH),
                        ("이번 비용", f"${SPENT[0]:.2f} (예산 ${BUDGET_USD:.2f})"), ("누적 비용", f"${STATE['total_cost']:.2f}"),
                        ("상태", "예산 도달로 중단됨 → 다시 실행하면 이어서" if stopped else "완료")], columns=["항목", "값"])
with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
    verdict.to_excel(xw, sheet_name="판정", index=False)
    summary.to_excel(xw, sheet_name="요약", index=False)
    det.to_excel(xw, sheet_name="보유기간별", index=False)
    hv.to_excel(xw, sheet_name="견고성", index=False)
    df.merge(d[["accession", "rationale"]], on="accession", how="left").sort_values("accepted_et").to_excel(xw, sheet_name="발표별 데이터", index=False)
    for ws in xw.book.worksheets:
        for c in ws[1]:
            c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="1F3864")
        for col in ws.columns:
            ws.column_dimensions[get_column_letter(col[0].column)].width = max(8, min(60, max(len(str(c.value or "")) for c in col) + 2))
        ws.freeze_panes = "A2"
with open(P_LOG, "a", encoding="utf-8") as fh:
    fh.write(f"## 🧪 중형주(S&P 400) 2분기 백필 ({today}, {len(df)}건, 기준 {RID}, 비교 {BENCH})\n"
             f"- M1 {verdict.iloc[0]['판정']}: {verdict.iloc[0]['결과']}\n- M2 {verdict.iloc[1]['판정']}: {verdict.iloc[1]['결과']}\n"
             + ("- ⚠️ 예산 도달로 일부만 채점됨\n" if stopped else "") + "\n")
print(f"\n📊 리포트 저장: {xlsx}")
