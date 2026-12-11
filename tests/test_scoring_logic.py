"""채점 로직 회귀 시험 — 가짜 응답만 쓴다 (네트워크·키·비공개 값 없음).

earnings_ai.py 는 모듈 최상위에서 실행되는 스크립트라 import 할 수 없다. 그래서 필요한 함수만 소스에서
뽑아(ast) 가짜 클라이언트와 함께 따로 실행한다. 스크립트 본문은 건드리지 않는다.
"""
import ast
import datetime as dt
import json
import os
import types

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = open(os.path.join(ROOT, "earnings_ai.py"), encoding="utf-8").read()
WANT = {"parse_json", "spearman", "entry_date_for", "score_release", "scoring_system", "call_claude"}


def load(call_claude=None):
    tree = ast.parse(SRC)
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in WANT]
    ns = {"json": json, "np": np, "pd": pd, "dt": dt, "SPENT": [0.0], "SCORE_FMT": "", "MODEL": "m",
          "PRICE_IN": 1.0, "PRICE_OUT": 1.0, "STATE": {"rubrics": {"1": "R"}, "rubric_ver": 1}}
    exec(compile(ast.Module(body=body, type_ignores=[]), "earnings_ai_extract", "exec"), ns)
    if call_claude:
        ns["call_claude"] = call_claude
    return types.SimpleNamespace(**ns), ns


def resp(inp, out, stop="end_turn"):
    return types.SimpleNamespace(usage=types.SimpleNamespace(input_tokens=inp, output_tokens=out), stop_reason=stop,
                                 content=[])


def test_parse_json_strips_fences_and_prose():
    m, _ = load()
    assert m.parse_json('말머리 ```json\n{"score": 2}\n``` 끝') == {"score": 2}


def test_parse_json_without_braces_raises():
    m, _ = load()
    with pytest.raises(json.JSONDecodeError):
        m.parse_json("no json here")


def test_score_is_clipped_and_cast_to_int():
    seq = iter([(resp(10, 5), '{"score": 99, "confidence": 0}')])
    m, ns = load(lambda *a, **k: next(seq))
    out, it, ot, cost = m.score_release("T", "text")
    assert (out["score"], out["confidence"]) == (5, 1) and (it, ot) == (10, 5)


def test_retry_once_when_first_reply_has_no_json_and_cost_counts_both_calls():
    calls = []
    def fake(system, user, mt, model, pin, pout):
        calls.append(user)
        ns["SPENT"][0] += 1.0
        return resp(1, 1), ('no json' if len(calls) == 1 else '{"score": -3, "confidence": 4}')
    m, ns = load(fake)
    out, _, _, cost = m.score_release("T", "text")
    assert out["score"] == -3 and len(calls) == 2 and cost == 2.0


def test_two_bad_replies_raise_value_error():
    m, _ = load(lambda *a, **k: (resp(1, 1, "max_tokens"), "no json"))
    with pytest.raises(ValueError):
        m.score_release("T", "text")


def test_exception_from_the_api_is_not_counted_in_spent():
    """현재 동작을 고정: 예외로 끝난 호출은 SPENT 에 들어가지 않는다(청구됐을 수 있음 → 장부 과소)."""
    def boom(*a, **k):
        raise ConnectionError("dropped")
    m, ns = load(boom)
    with pytest.raises(ConnectionError):
        m.score_release("T", "text")
    assert ns["SPENT"][0] == 0.0


def test_spearman_needs_five_points():
    m, _ = load()
    assert np.isnan(m.spearman(pd.Series([1, 2, 3, 4]), pd.Series([1, 2, 3, 4])))
    assert m.spearman(pd.Series([1, 2, 3, 4, 5]), pd.Series([1, 2, 3, 4, 5])) == pytest.approx(1.0)
    assert m.spearman(pd.Series([1, 2, 3, 4, 5]), pd.Series([5, 4, 3, 2, 1])) == pytest.approx(-1.0)


@pytest.mark.parametrize("ts,expect", [
    ("2026-12-09 08:00", "2026-12-09"),   # 장 시작 전 → 당일
    ("2026-12-09 09:30", "2026-12-10"),   # 정각 이후 → 다음 거래일
    ("2026-12-09 17:00", "2026-12-10"),
    ("2026-12-11 17:00", "2026-12-14"),   # 금요일 장 마감 뒤 → 월요일
    ("2026-12-12 08:00", "2026-12-14"),   # 토요일 → 월요일
])
def test_entry_date_for(ts, expect):
    m, _ = load()
    assert str(m.entry_date_for(pd.Timestamp(ts))) == expect
