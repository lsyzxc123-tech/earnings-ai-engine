"""평가·비용 계산 정확도 — 엔진 계산을 손계산과 대조한다 (가짜 가격·가짜 응답만, 네트워크·키·비공개 값 없음).

스크립트들은 모듈 최상위에서 실행되므로 필요한 함수만 소스에서 뽑아(ast) 따로 실행한다. 스크립트 본문은 건드리지 않는다.
알려진 결함은 xfail(strict) 로 남긴다 — 고치면 xpass 로 시험이 실패하니 그때 표시를 지운다.
"""
import ast
import datetime as dt
import json
import os
import sys
import threading
import types
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import market_session  # noqa: E402
import price_guard  # noqa: E402

ET = ZoneInfo("America/New_York")
HOLD = 4                                      # 시험용 보유 기간 (실제 값은 비공개 core)


def funcs(file, names, ns):
    tree = ast.parse(open(os.path.join(ROOT, file), encoding="utf-8").read())
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in body} == set(names), file
    exec(compile(ast.Module(body=body, type_ignores=[]), f"{file}_extract", "exec"), ns)
    return ns


# ───────── 진입일 ─────────
def test_entry_date_rule_is_the_same_in_every_script():
    dumps = []
    for f in ("earnings_ai.py", "backfill.py", "midcap.py"):
        tree = ast.parse(open(os.path.join(ROOT, f), encoding="utf-8").read())
        fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "entry_date_for"]
        assert len(fn) == 1, f
        dumps.append(ast.dump(fn[0]))
    assert len(set(dumps)) == 1      # 세 벌이 따로 고쳐지면 본 운영·백필·중형주 진입일이 갈라진다


@pytest.mark.xfail(strict=True, reason="결함(실제 자료에서 확인): 휴장일 전날 장중·장 마감 뒤 발표의 진입일이 휴장일로 기록됨 (주말만 건너뜀)")
@pytest.mark.parametrize("ts,expect", [
    ("2026-11-25 11:00", "2026-11-27"),   # 추수감사절 전날 장중 → 금요일
    ("2026-12-24 17:00", "2026-12-28"),   # 성탄절 전날 장 마감 뒤 → 다음 주 월요일
    ("2026-11-26 08:00", "2026-11-27"),   # 휴장일 장 시작 전 → 다음 거래일
])
def test_entry_date_skips_market_holidays(ts, expect):
    ns = funcs("earnings_ai.py", ["entry_date_for"], {"dt": dt})
    assert str(ns["entry_date_for"](pd.Timestamp(ts))) == expect


def test_entry_date_matches_the_trading_calendar_on_ordinary_days():
    ns = funcs("earnings_ai.py", ["entry_date_for"], {"dt": dt})
    for d in pd.bdate_range("2026-03-02", "2026-03-31"):   # 휴장일 없는 달
        for hhmm, nxt in (("08:00", False), ("09:30", True), ("16:30", True)):
            t = pd.Timestamp(f"{d.date()} {hhmm}")
            want = market_session.next_trading_day(d.date()) if nxt else d.date()
            assert ns["entry_date_for"](t) == want


# ───────── 20거래일 평가 (evaluate) ─────────
DAYS = pd.bdate_range("2026-10-01", "2026-10-30")


def fake_download(prices):
    frames = {t: pd.DataFrame({"Open": o, "High": np.maximum(o, c), "Low": np.minimum(o, c), "Close": c,
                               "Volume": 1000.0}, index=idx) for t, (idx, o, c) in prices.items()}
    return pd.concat(frames, axis=1)


def evaluate(raw, j):
    ns = {"pd": pd, "np": np, "yf": types.SimpleNamespace(download=lambda *a, **k: raw), "price_guard": price_guard,
          "now_et": dt.datetime(2026, 11, 2, 7, 0, tzinfo=ET), "HOLD_DAYS": HOLD}
    return funcs("earnings_ai.py", ["evaluate"], ns)["evaluate"](j)


def line(start, step):
    o = start + step * np.arange(len(DAYS), dtype=float)
    return DAYS, o, o + step / 2


def test_evaluate_matches_hand_calculation():
    raw = fake_download({"AAA": line(100, 1.0), "SPY": line(400, 2.0)})
    j = pd.DataFrame([{"ticker": "AAA", "entry_date": "2026-10-05"},      # 월요일 (DAYS[2])
                      {"ticker": "AAA", "entry_date": "2026-10-04"},      # 일요일 → 다음 봉(월) 시가
                      {"ticker": "AAA", "entry_date": "2026-10-28"}])     # 끝까지 4봉이 안 됨 → 보유중
    ev = evaluate(raw, j)
    o, c = line(100, 1.0)[1:]
    so, sc = line(400, 2.0)[1:]
    stock = c[2 + HOLD - 1] / o[2] - 1
    spy = sc[2 + HOLD - 1] / so[2] - 1
    for k in (0, 1):
        r = ev.iloc[k]
        assert r["status"] == "완료"
        assert r["stock_ret%"] == round(stock * 100, 2) and r["spy_ret%"] == round(spy * 100, 2)
        assert r["excess%"] == round((stock - spy) * 100, 2)
        assert r["entry_px"] == round(o[2], 2) and str(r["exit_date"]) == str(DAYS[2 + HOLD - 1].date())
    assert ev.iloc[2]["status"] == "보유중 D+3" and ev.iloc[2]["days_left"] == HOLD - 3


@pytest.mark.xfail(strict=True, reason="결함(실제 자료에서 확인): 가격 자료가 진입일 전에 끝난 종목(상장폐지 등)이 영원히 '진입대기'로 남음")
def test_ticker_whose_prices_end_before_entry_is_not_waiting_forever():
    idx, o, c = line(100, 1.0)
    raw = fake_download({"GONE": (idx[:10], o[:10], c[:10]), "SPY": line(400, 2.0)})
    ev = evaluate(raw, pd.DataFrame([{"ticker": "GONE", "entry_date": str(idx[12].date())}]))
    assert ev.iloc[0]["status"] != "진입대기"


# ───────── 병렬 채점 행별 비용 (backfill·midcap) ─────────
class FakeClient:
    """호출 4개가 동시에 진행되도록 묶는 가짜 API. 호출당 비용 1.0 (입력 100만 토큰 × 단가 1)."""
    def __init__(self, n):
        self.barrier = threading.Barrier(n, timeout=10)
        self.messages = self

    def create(self, **kw):
        self.barrier.wait()
        return types.SimpleNamespace(usage=types.SimpleNamespace(input_tokens=1_000_000, output_tokens=0),
                                     content=[types.SimpleNamespace(type="text", text=json.dumps({"score": 1, "confidence": 2}))])


def threaded_rows(file):
    n = 4
    ns = {"np": np, "json": json, "dt": dt, "KST": ZoneInfo("Asia/Seoul"), "CLIENT": FakeClient(n),
          "SPENT": [0.0], "_cost_lock": threading.Lock(), "OUT_FMT": "", "MODEL": "m", "PRICE_IN": 1.0, "PRICE_OUT": 0.0,
          "BUDGET_USD": 1e9, "fetch_release": lambda f: ("text", "doc"), "new_rows": [], "lock_rows": threading.Lock(),
          "skipped": [0], "RUBRICS": {"r1": "R"}, "done_pairs": set(), "RUBRIC": "R", "RID": "r1"}
    funcs(file, ["parse_json", "call_claude", "score", "entry_date_for", "work"], ns)
    filings = [{"accession": f"A{i}", "ticker": f"T{i}", "accepted": pd.Timestamp("2026-10-01 08:00")} for i in range(n)]
    ts = [threading.Thread(target=ns["work"], args=(f,)) for f in filings]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return ns["new_rows"], ns["SPENT"][0]


@pytest.mark.xfail(strict=True, reason="결함(실제 자료에서 확인): 병렬 채점의 행별 cost_usd 가 다른 스레드의 비용까지 더해 부풀려짐 (공유 누적값 차이로 계산)")
@pytest.mark.parametrize("file", ["backfill.py", "midcap.py"])
def test_row_costs_add_up_to_what_was_spent(file):
    rows, spent = threaded_rows(file)
    assert len(rows) == 4 and spent == pytest.approx(4.0)
    assert sum(r["cost_usd"] for r in rows) == pytest.approx(spent)


def test_single_thread_daily_run_row_cost_is_exact():
    """매일 실행(earnings_ai.score_release)은 한 줄씩 차례로 채점하므로 행별 비용 = 실제 비용."""
    spent = [0.0]

    def call_claude(system, user, max_tokens, model, pin, pout):
        spent[0] += 0.25
        return types.SimpleNamespace(content=[], stop_reason="end_turn",
                                     usage=types.SimpleNamespace(input_tokens=1, output_tokens=1)), '{"score": 9}'
    ns = funcs("earnings_ai.py", ["parse_json", "score_release", "scoring_system"],
               {"json": json, "np": np, "SPENT": spent, "SCORE_FMT": "", "MODEL": "m", "PRICE_IN": 1, "PRICE_OUT": 1,
                "STATE": {"rubrics": {"1": "R"}, "rubric_ver": 1}})
    ns["call_claude"] = call_claude
    out, _, _, cost = ns["score_release"]("T", "text")
    assert cost == pytest.approx(0.25) and out["score"] == 5 and out["confidence"] == 1
