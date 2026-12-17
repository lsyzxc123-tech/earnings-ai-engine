"""평가 가격 결측 시험 (가짜 가격 응답만, 네트워크·키·비공개 값 없음).

재현: 가격 공급처가 마지막 거래일 줄을 날짜만 두고 시가·종가를 빈 채로 돌려주면(거래량 칸만 있어
`dropna(how="all")` 로 안 지워짐), 예전 evaluate() 는 보유 건의 기준일(last_date)을 그 날짜로 채우고
종가·수익률은 빈칸으로 남긴 채 조용히 끝났다.
고친 뒤: 그 줄은 버리고 직전 가격으로 계산하며, 평가 중인 건 대부분이 이렇게 되면 실패로 끝낸다.

earnings_ai.py 는 모듈 최상위에서 실행되는 스크립트라 import 할 수 없어 evaluate() 만 소스에서 뽑아(ast) 실행한다.
"""
import ast
import datetime as dt
import os
import sys
import types
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import price_guard  # noqa: E402

SRC = open(os.path.join(ROOT, "earnings_ai.py"), encoding="utf-8").read()
TREE = ast.parse(SRC)
ET = ZoneInfo("America/New_York")
HOLD = 20                                     # 시험용 보유 기간 (실제 값은 비공개 core)
DAYS = pd.bdate_range("2026-10-01", "2026-12-15")
LAST = DAYS[-1]


def fake_download(tickers, blank_last=(), missing=()):
    """yf.download(group_by="ticker") 모양의 가짜 응답. blank_last 종목은 마지막 줄 가격이 비고 거래량만 있음."""
    frames = {}
    for k, t in enumerate(tickers):
        if t in missing:
            continue
        base = 100.0 + 10 * k
        close = base + np.arange(len(DAYS), dtype=float)
        f = pd.DataFrame({"Open": close - 0.5, "High": close + 1, "Low": close - 1, "Close": close,
                          "Volume": 1000.0}, index=DAYS)
        if t in blank_last:
            f.loc[LAST, ["Open", "High", "Low", "Close"]] = np.nan
            f.loc[LAST, "Volume"] = 0.0
        frames[t] = f
    return pd.concat(frames, axis=1)


def load_evaluate(raw, now_et):
    fn = [n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "evaluate"]
    assert fn, "evaluate() 를 못 찾음"
    yf = types.SimpleNamespace(download=lambda *a, **k: raw)
    ns = {"pd": pd, "np": np, "yf": yf, "now_et": now_et, "HOLD_DAYS": HOLD, "price_guard": price_guard}
    exec(compile(ast.Module(body=fn, type_ignores=[]), "earnings_ai_extract", "exec"), ns)
    return ns["evaluate"]


def journal(n_hold, n_done=3):
    rows = []
    for i in range(n_done):                                        # 끝난 건 (마지막 봉과 무관)
        rows.append({"ticker": f"D{i}", "entry_date": str(DAYS[5].date())})
    for i in range(n_hold):                                        # 보유 중 (마지막 봉까지 평가)
        rows.append({"ticker": f"H{i}", "entry_date": str(DAYS[-(3 + i % 10)].date())})
    return pd.DataFrame(rows)


def tickers(j):
    return sorted(set(j["ticker"]) | {"SPY"})


PREMARKET = dt.datetime(2026, 12, 16, 7, 40, tzinfo=ET)     # 장 전 실행 (마지막 봉 = 전 거래일)


def holding(ev):
    return ev[ev["status"].astype(str).str.startswith("보유중")]


def test_all_prices_blank_on_last_bar_fails_instead_of_saving_blanks():
    # 재현: 모든 종목·SPY 의 마지막 봉 가격이 빔 → 예전 코드는 빈칸 + 기준일 채움으로 조용히 끝남
    j = journal(10)
    raw = fake_download(tickers(j), blank_last=tickers(j))
    ev_fn = load_evaluate(raw, PREMARKET)
    with pytest.raises(SystemExit) as e:
        ev_fn(j)
    assert e.value.code not in (None, 0)                  # 0 아닌 종료 코드 = 실행 실패 → 경보


def test_no_row_has_last_date_without_last_price():
    # 가격이 빈 봉의 날짜를 기준일로 쓰지 않는다 (한도 아래라 실패는 안 함)
    j = journal(10)
    blank = ["H0", "H1"]
    raw = fake_download(tickers(j), blank_last=blank)
    ev = load_evaluate(raw, PREMARKET)(j)
    with_date = ev[ev["last_date"].notna()]
    assert with_date["last_px"].notna().all()
    assert with_date[["stock_ret%", "spy_ret%", "excess%"]].notna().all().all()
    h = holding(ev).set_index("ticker")
    for t in blank:                                       # 빈 종목은 직전 거래일 가격으로
        assert h.loc[t, "last_date"] == DAYS[-2].date()
        assert h.loc[t, "last_px"] == pytest.approx(raw[t]["Close"].iloc[-2])
    ok = h.drop(index=blank)                              # 나머지는 마지막 거래일 그대로
    assert (ok["last_date"] == LAST.date()).all()


def test_benchmark_blank_fails():
    # SPY 마지막 봉만 비어도 보유 건 전부의 시장 수익률이 어긋나므로 실패
    j = journal(10)
    raw = fake_download(tickers(j), blank_last=["SPY"])
    with pytest.raises(SystemExit) as e:
        load_evaluate(raw, PREMARKET)(j)
    assert e.value.code not in (None, 0)


def test_most_tickers_missing_fails_few_missing_passes():
    j = journal(10)
    hold = [f"H{i}" for i in range(10)]
    few = load_evaluate(fake_download(tickers(j), missing=hold[:2]), PREMARKET)(j)
    assert (few["status"] == "데이터없음").sum() == 2     # 예전과 같은 표시
    with pytest.raises(SystemExit):
        load_evaluate(fake_download(tickers(j), missing=hold[:8]), PREMARKET)(j)


def test_clean_data_unchanged():
    # 정상 자료에서는 결과가 다듬기 전과 같다 (마지막 봉 사용, 빈칸 없음)
    j = journal(10)
    ev = load_evaluate(fake_download(tickers(j)), PREMARKET)(j)
    h = holding(ev)
    assert len(h) == 10 and (h["last_date"] == LAST.date()).all()
    assert h[["last_px", "stock_ret%", "spy_ret%", "excess%"]].notna().all().all()
    assert (ev["status"] == "완료").sum() == 3


def test_entry_on_blank_bar_waits():
    # 진입일 봉의 가격이 비면 진입가 없는 '보유중' 대신 진입대기로 둔다
    j = pd.DataFrame([{"ticker": f"H{i}", "entry_date": str(DAYS[-3].date())} for i in range(5)]
                     + [{"ticker": "N", "entry_date": str(LAST.date())}])
    ev = load_evaluate(fake_download(tickers(j), blank_last=["N"]), PREMARKET)(j)
    assert ev.set_index("ticker").loc["N", "status"] == "진입대기"


def test_guard_runs_before_evaluation_file_is_written():
    # 실패하면 evaluation.csv 는 덮어쓰지 않는다 (평가가 파일 저장보다 먼저)
    assert SRC.index("ev = evaluate(journal)") < SRC.index('ev.to_csv(f"{BASE}/evaluation.csv"')
    body = ast.get_source_segment(SRC, [n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "evaluate"][0])
    assert "price_guard.check(" in body


def test_threshold_is_a_safety_limit_not_strategy_value():
    assert 0 < price_guard.MAX_STALE_FRAC < 1


def test_few_live_with_missing_data_does_not_fail_every_day():
    # 평가 중 건수가 적을 때 1건 자료 없음으로 매일 실패하지 않음 (예전처럼 '데이터없음' 저장)
    j = journal(1)
    ev = load_evaluate(fake_download(tickers(j), missing=["H0"]), PREMARKET)(j)
    assert (ev["status"] == "데이터없음").sum() == 1
