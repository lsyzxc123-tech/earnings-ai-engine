# -*- coding: utf-8 -*-
"""Earnings AI v2 — 매일 자동 실행용 (GitHub Actions)
SEC 실적 발표문을 Claude가 읽고 채점(챔피언 + 도전자 기준) → 가상 매매 기록 → 성적표
→ 기준 경쟁(승격·퇴장·새 도전자 생성) + 변경 메모 → reports/날짜.xlsx 저장
"""
import os
SEC_USER_AGENT  = os.environ.get("SEC_USER_AGENT", "Your Name your@email.com")   # GitHub Secrets에서 읽음
MODEL           = "claude-haiku-5-5"           # 발표문 분석 모델 (저렴). 정확도를 높이려면 "claude-sonnet-5-5"
PRICE_IN, PRICE_OUT = 0.10, 0.50                # 100만 토큰당 $ (Haiku 5.5). Sonnet 5.5는 2.0, 10.0
IMPROVE_MODEL   = "claude-sonnet-5-5"          # 새 도전자 기준을 만드는 모델 (가끔만 실행, 회당 약 $0.05)
IMPROVE_PRICE_IN, IMPROVE_PRICE_OUT = 2.0, 10.0
MAX_DOCS_PER_RUN = 60                           # 한 번 실행에 분석할 최대 발표문 수 (비용 제한)
LOOKBACK_DAYS   = 5                             # 며칠 전 발표까지 찾을지
import corecfg
_K = corecfg.params('earnings_ai')
HOLD_DAYS = _K["HOLD_DAYS"]  # 가상 보유 기간 (거래일)
LONG_TH = _K["LONG_TH"]
SHORT_TH = _K["SHORT_TH"]  # 점수 이 이하 → '피해야 할 종목' 기록 (평가용)
MIN_CLOSED_FOR_UPDATE = _K["MIN_CLOSED_FOR_UPDATE"]  # 새 도전자를 만들 때 참고할 챔피언 완료 거래 최소 수
# --- 기준 경쟁 (챔피언 vs 도전자) ---
N_CHALLENGERS = _K["N_CHALLENGERS"]  # 동시에 경쟁하는 도전자 수 (많을수록 가짜 승자 위험↑, 비용↑)
MIN_SHADOW = _K["MIN_SHADOW"]  # 승패 판정에 필요한 '같은 발표' 완료 건수
MARGIN = _K["MARGIN"]  # 순위상관이 이만큼 이상 차이 나야 승패 인정
CHALLENGE_MIN_DAYS = _K["CHALLENGE_MIN_DAYS"]  # 도전자 등록 후 최소 경쟁 기간 (일)
TIE_RETIRE_N = _K["TIE_RETIRE_N"]  # 이만큼 쌓여도 승부가 안 나면 무승부로 퇴장
LONG_CONF_MIN = _K["LONG_CONF_MIN"]                 # 가상 매수에 필요한 최소 확신도
SCORE_FMT = corecfg.prompt("earnings_ai.SCORE_FMT")  # 채점 출력 형식 (루브릭 뒤에 붙임)
MAX_CHARS       = 40000                         # 발표문 최대 길이 (약 1만 토큰)

import os, io, re, json, time, math, datetime as dt
import numpy as np
import pandas as pd
import requests
from zoneinfo import ZoneInfo
def display(x):
    print(x.to_string() if hasattr(x, "to_string") else x)

BASE = os.environ.get("EAI_DATA_DIR", "data")
REPORTS = os.environ.get("EAI_REPORT_DIR", "reports")
os.makedirs(BASE, exist_ok=True); os.makedirs(REPORTS, exist_ok=True)
P_JOURNAL, P_STATE, P_LOG = f"{BASE}/journal.csv", f"{BASE}/state.json", f"{BASE}/changelog.md"
ET, KST = ZoneInfo("America/New_York"), ZoneInfo("Asia/Seoul")
now_et = dt.datetime.now(ET)

# 회차 시각 확인 (실행 제어만, 분석·평가와 무관): 게이트가 정한 회차가 있고 분석 시작이 장 시작에 너무 가까우면
# 아무 파일도 쓰기 전에 멈춘다. 회차 값이 없으면(손으로 돌린 진단 등) 예전과 같다.
import market_session
_target = os.getenv("TARGET_SESSION", "")
if _target and market_session.too_late(_target, dt.datetime.now(ET)):
    print(f"회차 {_target} 분석 시작이 장 시작에 너무 가까움 — 건너뜀 (지난 회차 소급 금지)")
    market_session.mark("not_ready")
    raise SystemExit(0)

DEFAULT_RUBRIC = corecfg.prompt("earnings_ai.DEFAULT_RUBRIC")

def load_state():
    if os.path.exists(P_STATE):
        return json.load(open(P_STATE, encoding="utf-8"))
    st = {"rubric_ver": 1, "rubrics": {"1": DEFAULT_RUBRIC}, "last_update": None, "total_cost": 0.0}
    json.dump(st, open(P_STATE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return st
def save_state():
    json.dump(STATE, open(P_STATE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

STATE = load_state()
P_SHADOW = f"{BASE}/shadow.csv"
SCOLS = ["accession", "ticker", "cid", "score", "confidence", "guidance", "growth", "rationale", "cost_usd", "scored_kst"]
shadow = pd.read_csv(P_SHADOW) if os.path.exists(P_SHADOW) else pd.DataFrame(columns=SCOLS)

COMMON_HEAD = corecfg.prompt("earnings_ai.COMMON_HEAD")
INITIAL_CHALLENGERS = _K["INITIAL_CHALLENGERS"]
if "challengers" not in STATE:
    today0 = dt.datetime.now(KST).strftime("%Y-%m-%d")
    STATE["challengers"] = [dict(c, created=str(now_et.date())) for c in INITIAL_CHALLENGERS]
    STATE["retired"], STATE["next_cid"] = [], 3
    save_state()
    with open(P_LOG, "a", encoding="utf-8") as fh:
        fh.write(f"## 기준 경쟁 시작 ({today0})\n- 챔피언: 루브릭 v{STATE['rubric_ver']}\n"
                 + "".join(f"- 도전자 {c['id']} '{c['name']}' 등록: {c['hypothesis']}\n" for c in INITIAL_CHALLENGERS)
                 + f"- 규칙: 같은 발표 완료 {MIN_SHADOW}건 이상, 등록 {CHALLENGE_MIN_DAYS}일 이상, 순위상관 {MARGIN} 이상 차이 → 승격 또는 퇴장\n\n")
    print("🏁 기준 경쟁 시작: 도전자 C1, C2 등록")
JCOLS = ["accession", "ticker", "cik", "accepted_et", "entry_date", "rubric_ver", "model", "score", "confidence",
         "guidance", "growth", "tone", "flags", "rationale", "doc", "chars", "in_tok", "out_tok", "cost_usd", "scored_kst"]
journal = pd.read_csv(P_JOURNAL, dtype={"cik": str}) if os.path.exists(P_JOURNAL) else pd.DataFrame(columns=JCOLS)
for c in JCOLS:
    if c not in journal.columns:
        journal[c] = np.nan
# v1.2 이전에 '표지만 읽고' 채점된 기록 정리 → 다음 실행에서 제대로 다시 분석
bad = (journal["confidence"] == 1) & (journal["score"] == 0) & journal["rationale"].astype(str).str.contains("표지")
if bad.any():
    print(f"🧹 보도자료 대신 표지만 읽은 기록 {bad.sum()}건 삭제 → 이번 실행에서 다시 분석합니다: {', '.join(journal.loc[bad, 'ticker'])}")
    journal = journal[~bad].reset_index(drop=True)
    journal.to_csv(P_JOURNAL, index=False)
if not os.path.exists(P_LOG):
    open(P_LOG, "w", encoding="utf-8").write("# 📝 Earnings AI 변경 메모\n\n"
                                             f"## v1 ({now_et.astimezone(KST):%Y-%m-%d}) 시작\n- 기본 루브릭으로 시작\n\n")
print(f"📂 저장 위치: {BASE}")
print(f"📒 지금까지 분석한 발표문: {len(journal)}건 | 현재 루브릭 v{STATE['rubric_ver']} | 누적 API 비용 ${STATE['total_cost']:.2f}")

assert "your@email.com" not in SEC_USER_AGENT, "⚠️ 설정의 SEC_USER_AGENT에 본인 이름과 이메일을 넣어주세요"
assert SEC_USER_AGENT.isascii(), "⚠️ SEC_USER_AGENT에는 영문·숫자만 쓸 수 있습니다. 이름을 영문으로 바꿔주세요 (예: \"Hong Gildong hong@gmail.com\")"
assert "@" in SEC_USER_AGENT and " " in SEC_USER_AGENT.strip(), "⚠️ SEC_USER_AGENT는 '영문이름 이메일' 형식이어야 합니다"
SEC = requests.Session()
SEC.headers.update({"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"})

def sec_get(url, as_json=False):
    for k in range(3):
        r = SEC.get(url, timeout=20)
        time.sleep(0.12)                                  # SEC 제한: 초당 10회 미만
        if r.status_code == 200:
            return r.json() if as_json else r.text
        if r.status_code == 403 and k == 0:
            break                                         # 거부는 재시도해도 같음
        time.sleep(1 + k)
    raise RuntimeError(f"SEC 응답 {r.status_code}: {r.text[:120].strip()}")

def get_universe():
    html = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                        headers={"User-Agent": "Mozilla/5.0"}, timeout=20).text
    tb = [t for t in pd.read_html(io.StringIO(html)) if "Symbol" in t.columns][0]
    return {str(c).zfill(10): str(s).replace(".", "-") for s, c in zip(tb["Symbol"], tb["CIK"])}

def find_filings(universe, since):
    out, done = [], set(journal["accession"]) if len(journal) else set()
    fails, first_err = 0, None
    for i, (cik, tk) in enumerate(universe.items()):
        if i % 100 == 0:
            print(f"   공시 확인 중... {i}/{len(universe)} (실패 {fails})")
        if i == 20 and fails >= 15:
            raise RuntimeError(f"SEC 요청이 거의 모두 실패합니다 ({fails}/20). 첫 오류: {first_err}")
        try:
            rec = sec_get(f"https://data.sec.gov/submissions/CIK{cik}.json", as_json=True)["filings"]["recent"]
        except Exception as e:
            fails += 1
            first_err = first_err or f"{tk}: {type(e).__name__}: {str(e)[:150]}"
            continue
        for form, items, acc, acc_dt, doc in zip(rec["form"], rec.get("items", [""] * len(rec["form"])),
                                                 rec["accessionNumber"], rec["acceptanceDateTime"], rec["primaryDocument"]):
            if form != "8-K" or "2.02" not in str(items) or acc in done:
                continue
            t = pd.Timestamp(acc_dt[:19])                  # EDGAR 시각은 'Z'가 붙어도 실제로는 미 동부시간
            if t.date() < since:
                break                                      # recent는 최신순
            out.append({"accession": acc, "ticker": tk, "cik": cik, "accepted": t, "primary": doc})
    print(f"   공시 확인 완료: {len(universe)}개사 중 실패 {fails}건" + (f" | 첫 오류: {first_err}" if first_err else ""))
    return sorted(out, key=lambda x: x["accepted"])

def entry_date_for(t):
    d = t.date()
    if t.weekday() < 5 and t.time() < dt.time(9, 30):
        return d                                           # 장 시작 전 발표 → 당일 시가
    d += dt.timedelta(days=1)
    while d.weekday() >= 5:
        d += dt.timedelta(days=1)
    return d                                               # 장중·장 마감 후 발표 → 다음 거래일 시가

import warnings
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

def find_exhibit(f, base):
    """공시 목록 페이지에서 문서 유형이 EX-99.1(없으면 EX-99.x)인 파일을 찾음"""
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
    try:                                                    # 예비: 파일 이름 규칙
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
        return None, f"보도자료(EX-99) 없음"
    text = BeautifulSoup(sec_get(f"{base}/{doc}"), "lxml").get_text(" ")
    text = re.sub(r"\s+", " ", text).strip()
    hits = len(re.findall(FIN_WORDS, text[:MAX_CHARS], re.I))
    if len(text) < 3000 or hits < 5:
        return None, f"{doc}에 실적 내용이 거의 없음 (글자 {len(text)}, 실적 용어 {hits}개)"
    return text[:MAX_CHARS], doc

import anthropic
API_KEY = os.environ.get("ANTHROPIC_API_KEY")
assert API_KEY, "⚠️ ANTHROPIC_API_KEY가 없습니다. GitHub 저장소 Settings → Secrets에 등록하세요"
CLIENT = anthropic.Anthropic(api_key=API_KEY)

def scoring_system(rubric=None):
    return (rubric or STATE["rubrics"][str(STATE["rubric_ver"])]) + SCORE_FMT

def parse_json(s):
    s = s.replace("```json", "").replace("```", "")
    return json.loads(s[s.find("{"): s.rfind("}") + 1])

SPENT = [0.0]                                              # 실패한 호출 포함, 실제 청구되는 비용
def call_claude(system, user, max_tokens, model, pin, pout):
    resp = CLIENT.messages.create(model=model, max_tokens=max_tokens, system=system,
                                  messages=[{"role": "user", "content": user}])
    SPENT[0] += (resp.usage.input_tokens * pin + resp.usage.output_tokens * pout) / 1e6
    return resp, "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")

def score_release(ticker, text, rubric=None):
    before = SPENT[0]
    user = f"종목: {ticker}\n\n[실적 발표문]\n{text}"
    out = None
    for attempt in range(2):                               # JSON이 없으면 한 번 더 요청
        prompt = user if attempt == 0 else user + "\n\n위 발표문을 채점해 지정된 형식의 JSON 한 줄만 출력하라. 다른 말은 쓰지 마라."
        resp, txt = call_claude(scoring_system(rubric), prompt, 4000, MODEL, PRICE_IN, PRICE_OUT)
        if "{" in txt:
            try:
                out = parse_json(txt); break
            except json.JSONDecodeError:
                pass
    if out is None:
        kinds = ",".join(getattr(b, "type", "?") for b in resp.content)
        raise ValueError(f"JSON 없음 (중단사유={getattr(resp, 'stop_reason', '?')}, 블록={kinds}, "
                         f"출력토큰={resp.usage.output_tokens}, 앞부분='{txt[:60]}')")
    out["score"] = int(np.clip(int(out.get("score", 0)), -5, 5))
    out["confidence"] = int(np.clip(int(out.get("confidence", 1)), 1, 5))
    return out, resp.usage.input_tokens, resp.usage.output_tokens, SPENT[0] - before

universe = get_universe()
since = (now_et - dt.timedelta(days=LOOKBACK_DAYS)).date()
print(f"🔎 {since} 이후 실적 발표 검색 (S&P 500 {len(universe)}개사)...")
new = find_filings(universe, since)
print(f"   새 발표 {len(new)}건 발견 → 이번에 최대 {MAX_DOCS_PER_RUN}건 분석 (나머지는 다음 실행 때)")

spent0, rows, srows = SPENT[0], [], []
for f in new[:MAX_DOCS_PER_RUN]:
    try:
        text, doc = fetch_release(f)
        if text is None:
            print(f"   ⏭️ {f['ticker']}: {doc} → AI에 보내지 않고 건너뜀"); continue
        out, it, ot, cost = score_release(f["ticker"], text)
        row = {"accession": f["accession"], "ticker": f["ticker"], "cik": f["cik"],
               "accepted_et": f["accepted"].strftime("%Y-%m-%d %H:%M"), "entry_date": str(entry_date_for(f["accepted"])),
               "rubric_ver": STATE["rubric_ver"], "model": MODEL, "score": out["score"], "confidence": out["confidence"],
               "guidance": out.get("guidance", ""), "growth": out.get("growth", ""), "tone": out.get("tone", 0),
               "flags": "; ".join(out.get("flags", []) or []), "rationale": out.get("rationale", ""),
               "doc": doc, "chars": len(text),
               "in_tok": it, "out_tok": ot, "cost_usd": round(cost, 4), "scored_kst": dt.datetime.now(KST).strftime("%Y-%m-%d %H:%M")}
        rows.append(row)
        tag = "🟢 가상매수" if row["score"] >= LONG_TH and row["confidence"] >= LONG_CONF_MIN else ("🔴 회피" if row["score"] <= SHORT_TH else "⚪ 관망")
        print(f"   {tag} {f['ticker']:6s} 점수 {row['score']:+d} (확신 {row['confidence']}) | 가이던스 {row['guidance']} | "
              f"성장 {row['growth']} | 진입 {row['entry_date']} | ${cost:.3f}")
        print(f"        └ {row['rationale']}")
        ch_txt = []
        for ch in STATE["challengers"]:                    # 같은 발표문을 도전자 기준으로도 채점 (그림자 채점)
            try:
                co, _, _, cc = score_release(f["ticker"], text, ch["rubric"])
                srows.append({"accession": f["accession"], "ticker": f["ticker"], "cid": ch["id"], "score": co["score"],
                              "confidence": co["confidence"], "guidance": co.get("guidance", ""), "growth": co.get("growth", ""),
                              "rationale": co.get("rationale", ""), "cost_usd": round(cc, 4),
                              "scored_kst": dt.datetime.now(KST).strftime("%Y-%m-%d %H:%M")})
                ch_txt.append(f"{ch['id']} {co['score']:+d}")
            except Exception as e:
                ch_txt.append(f"{ch['id']} 실패")
        if ch_txt:
            print(f"        └ 도전자: {', '.join(ch_txt)}")
    except Exception as e:
        print(f"   ⚠️ {f['ticker']}: {type(e).__name__}: {str(e)[:120]}")
if rows:
    journal = pd.DataFrame(rows, columns=JCOLS) if journal.empty else pd.concat([journal, pd.DataFrame(rows, columns=JCOLS)], ignore_index=True)
    journal.to_csv(P_JOURNAL, index=False)
if srows:
    shadow = pd.DataFrame(srows, columns=SCOLS) if shadow.empty else pd.concat([shadow, pd.DataFrame(srows, columns=SCOLS)], ignore_index=True)
    shadow.to_csv(P_SHADOW, index=False)
run_cost = SPENT[0] - spent0
STATE["total_cost"] = round(STATE["total_cost"] + run_cost, 4); save_state()
print(f"\n💰 이번 실행 비용 ${run_cost:.3f} (실패한 호출 포함) | 누적 ${STATE['total_cost']:.2f} | 일지 총 {len(journal)}건")

import yfinance as yf
import price_guard
def evaluate(j):
    if j.empty:
        return pd.DataFrame()
    j = j.copy(); j["entry_date"] = pd.to_datetime(j["entry_date"])
    tks = sorted(set(j["ticker"]) | {"SPY"})
    raw = yf.download(tks, start=(j["entry_date"].min() - pd.Timedelta(days=7)).strftime("%Y-%m-%d"),
                      interval="1d", group_by="ticker", auto_adjust=True, progress=False)
    px = {t: raw[t].dropna(how="all") for t in tks if t in raw.columns.get_level_values(0)}
    spy = px["SPY"]
    if (now_et.hour, now_et.minute) < (16, 30):            # 장중이면 오늘 미완성 봉 제외
        px = {t: d[d.index.date < now_et.date()] for t, d in px.items()}; spy = px["SPY"]
    px = price_guard.check(j, px, HOLD_DAYS); spy = px["SPY"]   # 마지막 봉 가격이 빈 종목은 그 봉을 버림, 대부분 비면 실패
    res = []
    for _, r in j.iterrows():
        d = px.get(r["ticker"])
        if d is None or d.empty:
            res.append({"status": "데이터없음"}); continue
        pos = d.index.searchsorted(r["entry_date"]); spos = spy.index.searchsorted(r["entry_date"])
        if pos >= len(d) or spos >= len(spy):
            res.append({"status": "진입대기"}); continue
        i1 = min(pos + HOLD_DAYS - 1, len(d) - 1); s1 = min(spos + HOLD_DAYS - 1, len(spy) - 1)
        sr = d["Close"].iloc[i1] / d["Open"].iloc[pos] - 1
        mr = spy["Close"].iloc[s1] / spy["Open"].iloc[spos] - 1
        held = i1 - pos + 1
        if pos + HOLD_DAYS - 1 <= len(d) - 1:
            exit_d = d.index[pos + HOLD_DAYS - 1].date()
        else:                                                  # 아직 보유 중: 남은 거래일만큼 평일을 더해 예정일 추정
            exit_d = (d.index[-1] + pd.offsets.BDay(HOLD_DAYS - held)).date()
        res.append({"status": "완료" if pos + HOLD_DAYS - 1 <= len(d) - 1 else f"보유중 D+{held}",
                    "stock_ret%": round(sr * 100, 2), "spy_ret%": round(mr * 100, 2), "excess%": round((sr - mr) * 100, 2),
                    "entry_px": round(d["Open"].iloc[pos], 2), "last_px": round(d["Close"].iloc[i1], 2),
                    "last_date": d.index[i1].date(), "exit_date": exit_d, "days_left": HOLD_DAYS - held})
    res = pd.DataFrame(res).reindex(columns=["status", "stock_ret%", "spy_ret%", "excess%", "entry_px", "last_px",
                                             "last_date", "exit_date", "days_left"])
    return pd.concat([j.reset_index(drop=True), res], axis=1)

ev = evaluate(journal)
if ev.empty:
    print("아직 분석한 발표문이 없습니다.")
else:
    done = ev[ev["status"] == "완료"]
    longs = done[(done.score >= LONG_TH) & (done.confidence >= LONG_CONF_MIN)]
    print(f"📊 전체 {len(ev)}건 | 완료 {len(done)}건 | 보유중 {ev['status'].str.startswith('보유중').sum()}건 | 진입대기 {(ev['status'] == '진입대기').sum()}건")
    if len(done) >= 5:
        rho = done["score"].corr(done["excess%"], method="spearman")
        print(f"   순위 상관(점수 vs 초과수익): {rho:.2f}")
        for name, part in [("점수 ≥ +2", done[done.score >= 2]), ("−1 ~ +1", done[done.score.between(-1, 1)]), ("점수 ≤ −2", done[done.score <= -2])]:
            if len(part):
                print(f"   {name:8s}: {len(part):3d}건 | 평균 초과수익 {part['excess%'].mean():+.2f}% | 시장 이긴 비율 {(part['excess%'] > 0).mean() * 100:.0f}%")
        if len(longs):
            print(f"   🟢 가상 매수 {len(longs)}건: 평균 초과수익 {longs['excess%'].mean():+.2f}% (거래당, 비용 전)")
        if done["model"].nunique() > 1:
            for m, part in done.groupby("model"):
                if len(part) >= 5:
                    print(f"   모델 {m}: {len(part)}건, 상관 {part['score'].corr(part['excess%'], method='spearman'):.2f}")
        for v, part in done.groupby("rubric_ver"):
            if len(part) >= 5:
                print(f"   루브릭 v{v}: {len(part)}건, 상관 {part['score'].corr(part['excess%'], method='spearman'):.2f}, "
                      f"점수≥2 평균 {part[part.score >= 2]['excess%'].mean():+.2f}%")
    else:
        print("   완료된 거래가 5건 이상 쌓이면 성적이 표시됩니다 (발표 후 20거래일 필요).")
    show = ev[["ticker", "accepted_et", "entry_date", "score", "confidence", "guidance", "status", "excess%", "rationale"]]
    display(show.sort_values("accepted_et", ascending=False).head(20))
    if len(done) >= 5:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(14, 5))
        ax[0].scatter(done["score"] + np.random.uniform(-0.15, 0.15, len(done)), done["excess%"], alpha=0.6)
        ax[0].axhline(0, color="black", lw=1); ax[0].set_xlabel("AI score"); ax[0].set_ylabel("20-day excess return vs SPY (%)")
        ax[0].set_title("Score vs outcome (closed trades)"); ax[0].grid(alpha=0.3)
        g = done.groupby("score")["excess%"].mean()
        ax[1].bar(g.index, g.values, color=["#d62728" if v < 0 else "#2ca02c" for v in g.values])
        ax[1].axhline(0, color="black", lw=1); ax[1].set_title("Average excess return by score"); ax[1].set_xlabel("AI score")
        fig.tight_layout(); fig.savefig(f"{BASE}/report.png", dpi=100); plt.close(fig)
    ev.to_csv(f"{BASE}/evaluation.csv", index=False)

GENERATOR = corecfg.prompt("earnings_ai.GENERATOR")

def spearman(a, b):
    return a.corr(b, method="spearman") if len(a) >= 5 else np.nan

def league_table(ev):
    """챔피언과 각 도전자를 '같은 발표'끼리 짝지어 비교"""
    out = []
    if ev.empty:
        return pd.DataFrame()
    done = ev[(ev["status"] == "완료")][["accession", "score", "excess%"]]
    cur = ev[(ev["status"] == "완료") & (ev["rubric_ver"] == STATE["rubric_ver"]) & (ev["model"] == MODEL)]
    out.append({"기준": f"챔피언 v{STATE['rubric_ver']}", "상태": "챔피언", "가설": "현재 판정 기준", "등록일": "",
                "비교 건수": len(cur), "순위상관": round(spearman(cur["score"], cur["excess%"]), 3) if len(cur) >= 5 else np.nan,
                "챔피언 상관(같은 발표)": np.nan, "+2 이상 평균%": round(cur[cur.score >= 2]["excess%"].mean(), 2) if len(cur) else np.nan,
                "챔피언 +2 이상 평균%": np.nan})
    for ch in STATE["challengers"]:
        sh = shadow[shadow["cid"] == ch["id"]][["accession", "score"]].rename(columns={"score": "cscore"})
        m = done.merge(sh, on="accession")
        out.append({"기준": ch["id"], "상태": "도전자", "가설": f"{ch['name']}: {ch['hypothesis']}", "등록일": ch["created"],
                    "비교 건수": len(m), "순위상관": round(spearman(m["cscore"], m["excess%"]), 3) if len(m) >= 5 else np.nan,
                    "챔피언 상관(같은 발표)": round(spearman(m["score"], m["excess%"]), 3) if len(m) >= 5 else np.nan,
                    "+2 이상 평균%": round(m[m.cscore >= 2]["excess%"].mean(), 2) if len(m) else np.nan,
                    "챔피언 +2 이상 평균%": round(m[m.score >= 2]["excess%"].mean(), 2) if len(m) else np.nan})
    for r in STATE.get("retired", []):
        out.append({"기준": r["id"], "상태": r["result"], "가설": f"{r['name']}: {r['hypothesis']}", "등록일": r["created"],
                    "비교 건수": r.get("n", np.nan), "순위상관": r.get("rho_c", np.nan), "챔피언 상관(같은 발표)": r.get("rho_k", np.nan),
                    "+2 이상 평균%": np.nan, "챔피언 +2 이상 평균%": np.nan})
    return pd.DataFrame(out)

def log_write(lines):
    with open(P_LOG, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n\n")
    print("\n".join(lines))

def manage_challengers(ev):
    today = dt.datetime.now(KST).strftime("%Y-%m-%d")
    lt = league_table(ev)
    if lt.empty:
        print("⏳ 기준 경쟁: 아직 기록이 없습니다."); return lt
    # 1) 승격·퇴장 판정
    promoted = False
    for ch in list(STATE["challengers"]):
        r = lt[lt["기준"] == ch["id"]].iloc[0]
        n, rc, rk = r["비교 건수"], r["순위상관"], r["챔피언 상관(같은 발표)"]
        age = (now_et.date() - dt.date.fromisoformat(ch["created"])).days
        if n < MIN_SHADOW or age < CHALLENGE_MIN_DAYS or pd.isna(rc) or pd.isna(rk):
            print(f"⏳ {ch['id']} '{ch['name']}': 비교 {n}/{MIN_SHADOW}건, 경쟁 {age}/{CHALLENGE_MIN_DAYS}일 → 판정 대기"); continue
        top_ok = pd.isna(r["챔피언 +2 이상 평균%"]) or (pd.notna(r["+2 이상 평균%"]) and r["+2 이상 평균%"] >= r["챔피언 +2 이상 평균%"])
        result = None
        if rc - rk >= MARGIN and top_ok and not promoted:
            result = "승격"
            nv = max(int(k) for k in STATE["rubrics"]) + 1
            old = STATE["rubric_ver"]
            STATE["rubrics"][str(nv)] = f"[채점 루브릭 v{nv}] (도전자 {ch['id']} '{ch['name']}'에서 승격)\n" + ch["rubric"].split("\n", 1)[1]
            STATE["rubric_ver"] = nv; promoted = True
            log_write([f"## 🏆 도전자 {ch['id']} 승격: v{old} → v{nv} ({today})",
                       f"- **가설**: {ch['hypothesis']}",
                       f"- **근거**: 같은 발표 완료 {n}건에서 순위상관 도전자 {rc:.3f} vs 챔피언 {rk:.3f} (차이 {rc - rk:+.3f}, 기준 {MARGIN})",
                       f"- **+2 이상 평균 초과수익**: 도전자 {r['+2 이상 평균%']}% vs 챔피언 {r['챔피언 +2 이상 평균%']}%",
                       f"- 이후 모든 판정은 v{nv} 기준으로 합니다."])
        elif rk - rc >= MARGIN:
            result = "퇴장(패배)"
        elif n >= TIE_RETIRE_N:
            result = "퇴장(무승부)"
        if result:
            STATE["challengers"].remove(ch)
            STATE["retired"].append({k: ch[k] for k in ("id", "name", "hypothesis", "created")} |
                                    {"result": result, "ended": str(now_et.date()), "n": int(n), "rho_c": float(rc), "rho_k": float(rk)})
            if result != "승격":
                log_write([f"## ❌ 도전자 {ch['id']} {result} ({today})", f"- **가설**: {ch['hypothesis']}",
                           f"- **근거**: 같은 발표 완료 {n}건에서 순위상관 도전자 {rc:.3f} vs 챔피언 {rk:.3f}",
                           "- 챔피언 유지. 빈 자리에는 새 도전자가 들어갑니다."])
    save_state()
    # 2) 빈 자리 채우기: 챔피언이 틀린 패턴을 보고 Sonnet이 새 가설 설계
    while len(STATE["challengers"]) < N_CHALLENGERS:
        cur = ev[(ev["status"] == "완료") & (ev["rubric_ver"] == STATE["rubric_ver"]) & (ev["model"] == MODEL)]
        if len(cur) < MIN_CLOSED_FOR_UPDATE:                # 승격 직후엔 이전 판정 기록 전체를 참고 자료로 사용
            cur = ev[(ev["status"] == "완료") & (ev["model"] == MODEL)]
        if len(cur) < MIN_CLOSED_FOR_UPDATE:
            print(f"⏳ 새 도전자 생성 대기: 참고할 완료 거래 {len(cur)}/{MIN_CLOSED_FOR_UPDATE}건"); break
        cid = f"C{STATE['next_cid']}"
        d2 = cur.assign(err=(cur["excess%"] / 5 - cur["score"]).abs()).sort_values("err", ascending=False)
        lines = [f"새 도전자 ID: {cid}", "", "[현재 챔피언 루브릭]", STATE["rubrics"][str(STATE["rubric_ver"])], "",
                 "[현재 도전자]"] + [f"- {c['id']} {c['name']}: {c['hypothesis']}" for c in STATE["challengers"]] + \
                ["", "[퇴장한 도전자]"] + [f"- {r['id']} {r['name']} ({r['result']}): {r['hypothesis']}" for r in STATE["retired"]] + \
                ["", f"[최근 판정 기록 성과] 완료 {len(cur)}건, 순위상관 {spearman(cur['score'], cur['excess%']):.3f}", "", "[챔피언이 크게 틀린 15건]"]
        for _, r in d2.head(15).iterrows():
            lines.append(f"- {r.ticker}: 점수 {r.score:+d} | 가이던스 {r.guidance} 성장 {r.growth} | 실제 초과 {r['excess%']:+.2f}% | 근거: {r.rationale}")
        lines.append("\n[챔피언이 잘 맞힌 10건]")
        for _, r in d2.tail(10).iterrows():
            lines.append(f"- {r.ticker}: 점수 {r.score:+d} | 실제 초과 {r['excess%']:+.2f}% | 근거: {r.rationale}")
        s0 = SPENT[0]
        resp, txt = call_claude(GENERATOR.replace("{CID}", cid), "\n".join(lines), 8000, IMPROVE_MODEL, IMPROVE_PRICE_IN, IMPROVE_PRICE_OUT)
        STATE["total_cost"] = round(STATE["total_cost"] + SPENT[0] - s0, 4)
        out = parse_json(txt)
        ch = {"id": cid, "name": out["name"], "hypothesis": out["hypothesis"], "rubric": out["rubric"], "created": str(now_et.date())}
        STATE["challengers"].append(ch); STATE["next_cid"] += 1; save_state()
        log_write([f"## 🆕 새 도전자 {cid} '{ch['name']}' 등록 ({today})", f"- **가설**: {ch['hypothesis']}",
                   f"- **메모**: {out.get('memo', '')}"])
    return league_table(ev)

LEAGUE = manage_challengers(ev)
if not LEAGUE.empty:
    print("\n🥊 기준 경쟁 현황")
    display(LEAGUE[["기준", "상태", "비교 건수", "순위상관", "챔피언 상관(같은 발표)", "+2 이상 평균%", "챔피언 +2 이상 평균%"]])

print(open(P_LOG, encoding="utf-8").read())
print(f"현재 루브릭 v{STATE['rubric_ver']}:\n")
print(STATE["rubrics"][str(STATE["rubric_ver"])])

# ===== 8. 날짜별 엑셀 리포트 저장 =====
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
today_kst = dt.datetime.now(KST).strftime("%Y-%m-%d")
xlsx = f"{REPORTS}/{today_kst}.xlsx"
todays = journal[journal["scored_kst"].astype(str).str.startswith(today_kst)] if len(journal) else journal
new_df = todays.copy() if len(todays) else pd.DataFrame({"결과": ["오늘 새로 분석한 발표 없음"]})
if not new_df.empty and "score" in new_df.columns:
    new_df.insert(0, "판정", ["가상매수" if (r.score >= LONG_TH and r.confidence >= LONG_CONF_MIN) else ("회피" if r.score <= SHORT_TH else "관망")
                            for r in new_df.itertuples()])
    new_df = new_df[["판정", "ticker", "score", "confidence", "guidance", "growth", "entry_date", "rationale", "flags", "accepted_et", "doc", "cost_usd"]]
summary = [("기준일(한국)", today_kst), ("오늘 분석", f"{len(todays)}건"), ("오늘 비용", f"${run_cost:.3f}"),
           ("누적 비용", f"${STATE['total_cost']:.2f}"), ("현재 루브릭(챔피언)", f"v{STATE['rubric_ver']}"),
           ("도전자", ", ".join(f"{c['id']} {c['name']}" for c in STATE["challengers"]) or "없음"), ("일지 총", f"{len(journal)}건")]
if not ev.empty:
    done_ = ev[ev["status"] == "완료"]
    summary += [("완료 거래", f"{len(done_)}건"), ("보유중", f"{ev['status'].astype(str).str.startswith('보유중').sum()}건"),
                ("진입대기", f"{(ev['status'] == '진입대기').sum()}건")]
    if len(done_) >= 5:
        summary.append(("순위 상관(점수 vs 초과수익)", f"{done_['score'].corr(done_['excess%'], method='spearman'):.2f}"))
        for name, part in [("점수 ≥ +2", done_[done_.score >= 2]), ("−1 ~ +1", done_[done_.score.between(-1, 1)]), ("점수 ≤ −2", done_[done_.score <= -2])]:
            if len(part):
                summary.append((f"{name} 평균 초과수익", f"{part['excess%'].mean():+.2f}% ({len(part)}건, 승률 {(part['excess%'] > 0).mean() * 100:.0f}%)"))
        lg = done_[(done_.score >= LONG_TH) & (done_.confidence >= LONG_CONF_MIN)]
        if len(lg):
            summary.append(("가상매수 평균 초과수익", f"{lg['excess%'].mean():+.2f}% ({len(lg)}건)"))
    else:
        summary.append(("성적", "완료 거래 5건 이상부터 표시 (발표 후 20거래일 필요)"))
board = ev if not ev.empty else pd.DataFrame({"결과": ["기록 없음"]})
if not ev.empty:
    board = ev[["ticker", "accepted_et", "entry_date", "score", "confidence", "guidance", "status", "stock_ret%", "spy_ret%", "excess%",
                "rubric_ver", "model", "rationale"]].sort_values("accepted_et", ascending=False)
holding = pd.DataFrame({"결과": ["보유 중인 종목 없음"]})
if not ev.empty:
    op = ev[ev["status"].astype(str).str.startswith("보유중")].copy()
    if len(op):
        op["판정"] = np.where((op.score >= LONG_TH) & (op.confidence >= LONG_CONF_MIN), "가상매수",
                            np.where(op.score <= SHORT_TH, "회피", "관망"))
        holding = op[["판정", "ticker", "score", "entry_date", "entry_px", "last_px", "stock_ret%", "spy_ret%", "excess%",
                      "status", "days_left", "exit_date", "last_date"]].rename(columns={
            "ticker": "종목", "score": "AI점수", "entry_date": "진입일", "entry_px": "진입가", "last_px": "현재가(종가)",
            "stock_ret%": "수익률%", "spy_ret%": "SPY%", "excess%": "초과수익%", "status": "보유", "days_left": "남은 거래일",
            "exit_date": "매도 예정일", "last_date": "기준일"})
        holding["진입일"] = pd.to_datetime(holding["진입일"]).dt.date
        holding = holding.sort_values(["판정", "초과수익%"], ascending=[True, False])
        for tag in ("가상매수", "관망", "회피"):
            g = holding[holding["판정"] == tag]
            if len(g):
                summary.append((f"보유중 {tag} 평균 초과수익", f"{g['초과수익%'].mean():+.2f}% ({len(g)}건, 시장 이긴 비율 {(g['초과수익%'] > 0).mean() * 100:.0f}%)"))
log_lines = pd.DataFrame({"변경 메모": open(P_LOG, encoding="utf-8").read().splitlines()})
rubric_lines = pd.DataFrame({f"현재 루브릭 v{STATE['rubric_ver']}": STATE["rubrics"][str(STATE["rubric_ver"])].splitlines()})
with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
    pd.DataFrame(summary, columns=["항목", "값"]).to_excel(xw, sheet_name="요약", index=False)
    new_df.to_excel(xw, sheet_name="오늘 분석", index=False)
    holding.to_excel(xw, sheet_name="보유 현황", index=False)
    board.to_excel(xw, sheet_name="전체 성적표", index=False)
    (LEAGUE if not LEAGUE.empty else pd.DataFrame({"결과": ["기록 없음"]})).to_excel(xw, sheet_name="기준 경쟁", index=False)
    log_lines.to_excel(xw, sheet_name="변경 메모", index=False)
    rubric_lines.to_excel(xw, sheet_name="루브릭", index=False)
    hfill = PatternFill("solid", fgColor="1F3864")
    for ws in xw.book.worksheets:
        for c in ws[1]:
            c.font = Font(bold=True, color="FFFFFF"); c.fill = hfill
        for col in ws.columns:
            w = max(len(str(c.value or "")) for c in col)
            ws.column_dimensions[get_column_letter(col[0].column)].width = max(8, min(80, w + 2))
        ws.freeze_panes = "A2"
    from openpyxl.formatting.rule import CellIsRule
    wsh = xw.book["보유 현황"]
    hdr = [c.value for c in wsh[1]]
    for col_name in ("수익률%", "초과수익%"):
        if col_name in hdr and wsh.max_row > 1:
            L = get_column_letter(hdr.index(col_name) + 1); rng = f"{L}2:{L}{wsh.max_row}"
            wsh.conditional_formatting.add(rng, CellIsRule(operator="greaterThan", formula=["0"], fill=PatternFill("solid", fgColor="C6EFCE")))
            wsh.conditional_formatting.add(rng, CellIsRule(operator="lessThan", formula=["0"], fill=PatternFill("solid", fgColor="FFC7CE")))
    for name in ("오늘 분석", "전체 성적표"):
        ws = xw.book[name]
        for row in ws.iter_rows(min_row=2):
            for c in row:
                c.alignment = Alignment(wrap_text=isinstance(c.value, str) and len(c.value) > 60, vertical="top")
    if os.path.exists(f"{BASE}/report.png"):
        from openpyxl.drawing.image import Image as XLImage
        img = XLImage(f"{BASE}/report.png"); img.width, img.height = img.width * 0.7, img.height * 0.7
        xw.book["요약"].add_image(img, "D2")
print(f"\n📊 리포트 저장: {xlsx}")
