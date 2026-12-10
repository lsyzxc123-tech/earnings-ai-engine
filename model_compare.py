# -*- coding: utf-8 -*-
"""모델 비교 시험 (수동 1회): 이미 Haiku 로 채점해 20거래일 성적이 나온 발표 중 고정 규칙으로 뽑은 N건을
같은 기준(챔피언 루브릭)·같은 발표문으로 Sonnet 에도 채점시켜 data/model_compare.csv 에 쌓는다.
- 뽑는 규칙(결과를 보기 전에 고정): 현재 챔피언 기준 · Haiku 채점 · 20거래일 완료 · 학습 마감 + 여유 이후(진입일 2026-08-01 이후)
  → 접수번호 해시 순서로 앞에서 N건. 결과를 보고 고르지 않는다.
- 비용 상한(COMPARE_BUDGET) 넘기 전에 멈춘다. 다시 실행하면 이미 채점한 발표는 건너뛴다.
- 숫자 해석은 비공개 저장소 쪽(본사 성적표)에서 한다. 여기엔 값·결과를 적지 않는다.
"""
import hashlib
import io
import json
import os
import re
import time
import warnings

import anthropic
import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

import corecfg

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
MODEL, PRICE_IN, PRICE_OUT = "claude-sonnet-5-5", 2.0, 10.0
N = int(os.environ.get("COMPARE_N", "30"))
import runbudget  # noqa: E402
BUDGET = runbudget.usd("COMPARE_BUDGET", "0.90")
MIN_ENTRY = os.environ.get("COMPARE_MIN_ENTRY", "2026-08-01")
BASE = os.environ.get("EAI_DATA_DIR", "data")
P_OUT = f"{BASE}/model_compare.csv"
MAX_CHARS = 40000
UA = os.environ.get("SEC_USER_AGENT", "")
KEY = os.environ.get("ANTHROPIC_API_KEY")
assert UA.isascii() and "@" in UA, "SEC_USER_AGENT 필요"
assert KEY, "ANTHROPIC_API_KEY 필요"
SCORE_FMT = corecfg.prompt("earnings_ai.SCORE_FMT")
STATE = json.load(open(f"{BASE}/state.json", encoding="utf-8"))
RUBRIC = STATE["rubrics"][str(STATE["rubric_ver"])]
SEC = requests.Session()
SEC.headers.update({"User-Agent": UA, "Accept-Encoding": "gzip, deflate"})
CLIENT = anthropic.Anthropic(api_key=KEY, max_retries=5)
COLS = ["accession", "ticker", "model", "score", "confidence", "cost_usd", "excess%", "haiku_score", "haiku_cost_usd"]


def sec_get(url, as_json=False):
    for k in range(3):
        r = SEC.get(url, timeout=20)
        time.sleep(0.15)
        if r.status_code == 200:
            return r.json() if as_json else r.text
        time.sleep(1 + k)
    raise RuntimeError(f"SEC {r.status_code}")


def find_exhibit(acc, primary, base):
    try:
        page = sec_get(f"{base}/{acc}-index.htm")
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
    return None


def fetch_release(row):
    base = f"https://www.sec.gov/Archives/edgar/data/{int(row['cik'])}/{row['accession'].replace('-', '')}"
    doc = row.get("doc") if isinstance(row.get("doc"), str) and row.get("doc") else find_exhibit(row["accession"], None, base)
    if not doc:
        return None
    text = re.sub(r"\s+", " ", BeautifulSoup(sec_get(f"{base}/{doc}"), "lxml").get_text(" ")).strip()
    return text[:MAX_CHARS] if len(text) >= 3000 else None


def parse_json(s):
    s = s.replace("```json", "").replace("```", "")
    return json.loads(s[s.find("{"): s.rfind("}") + 1])


def score(ticker, text):
    user = f"종목: {ticker}\n\n[실적 발표문]\n{text}"
    spent = 0.0
    for attempt in range(2):
        p = user if attempt == 0 else user + "\n\n위 발표문을 채점해 지정된 형식의 JSON 한 줄만 출력하라. 다른 말은 쓰지 마라."
        resp = CLIENT.messages.create(model=MODEL, max_tokens=4000, system=RUBRIC + SCORE_FMT, messages=[{"role": "user", "content": p}])
        spent += (resp.usage.input_tokens * PRICE_IN + resp.usage.output_tokens * PRICE_OUT) / 1e6
        txt = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        if "{" in txt:
            try:
                o = parse_json(txt)
                return int(np.clip(int(o.get("score", 0)), -5, 5)), int(np.clip(int(o.get("confidence", 1)), 1, 5)), spent
            except Exception:
                pass
    return None, None, spent


def pick(journal, ev):
    """고정 규칙으로 뽑기 (결과를 보지 않고 해시 순서)."""
    j = journal[(journal["rubric_ver"] == STATE["rubric_ver"]) & (journal["model"] == "claude-haiku-5-5")]
    j = j[j["entry_date"] >= MIN_ENTRY]
    e = ev[(ev["status"] == "완료") & ev["excess%"].notna()][["accession", "excess%"]].drop_duplicates("accession")
    j = j.merge(e, on="accession")
    j = j.assign(_h=j["accession"].map(lambda a: hashlib.sha256(a.encode()).hexdigest())).sort_values("_h")
    return j.head(N)


def main():
    journal, ev = pd.read_csv(f"{BASE}/journal.csv"), pd.read_csv(f"{BASE}/evaluation.csv")
    out = pd.read_csv(P_OUT) if os.path.exists(P_OUT) else pd.DataFrame(columns=COLS)
    done = set(out.loc[out["model"] == MODEL, "accession"])
    spent, new = 0.0, []
    for _, r in pick(journal, ev).iterrows():
        if r["accession"] in done:
            continue
        if spent >= BUDGET:
            print("예산 상한에서 멈춤")
            break
        try:
            text = fetch_release(r)
            if text is None:
                continue
            s, c, cost = score(r["ticker"], text)
        except Exception as e:
            print("건너뜀:", type(e).__name__)
            continue
        spent += cost
        if s is None:
            continue
        new.append({"accession": r["accession"], "ticker": r["ticker"], "model": MODEL, "score": s, "confidence": c,
                    "cost_usd": round(cost, 4), "excess%": r["excess%"], "haiku_score": r["score"], "haiku_cost_usd": r["cost_usd"]})
    if new:
        pd.concat([out, pd.DataFrame(new, columns=COLS)], ignore_index=True).to_csv(P_OUT, index=False)
    print(f"새로 채점 {len(new)}건, 이번 비용 ${spent:.3f}")


if __name__ == "__main__":
    main()
