"""채점 응답 형식 경계 시험 — 지금 동작을 고정한다 (가짜 응답만, 네트워크·키·비공개 값 없음).

AI 응답이 약속한 형식을 벗어날 때 지금 코드가 어떻게 하는지 적어 둔다. 실행 코드는 바꾸지 않는다.
아래 '현재 동작' 시험 3묶음은 알려진 결함을 그대로 고정한 것이다. 고치는 변경(승인 대상)이 들어오면
이 시험들이 깨지므로, 그때 '고친 뒤 동작'으로 바꿔 쓴다.

  1) 점수 칸이 없으면 0점(관망)으로 조용히 기록된다.
  2) 점수가 숫자가 아니면 예외로 끝나 일지에 남지 않고, 다음 실행 때 같은 발표문을 다시 찾아 다시 채점한다(비용 반복).
  3) 위험 표시 칸이 목록이 아니라 글자 하나로 오면 글자 단위로 쪼개져 저장된다.

earnings_ai.py 는 모듈 최상위에서 실행되는 스크립트라 import 할 수 없다. 필요한 함수·식만 소스에서 뽑아(ast)
가짜 클라이언트와 함께 따로 실행한다.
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
TREE = ast.parse(SRC)
WANT = {"parse_json", "score_release", "scoring_system", "find_filings"}


def load(reply=None, journal=None, sec_get=None):
    """필요한 함수만 실행. reply: 가짜 AI 응답 글(문자열) 또는 응답 글을 돌려주는 함수."""
    body = [n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name in WANT]
    ns = {"json": json, "np": np, "pd": pd, "dt": dt, "SPENT": [0.0], "SCORE_FMT": "", "MODEL": "m",
          "PRICE_IN": 1.0, "PRICE_OUT": 1.0, "STATE": {"rubrics": {"1": "R"}, "rubric_ver": 1},
          "journal": journal if journal is not None else pd.DataFrame(columns=["accession"])}
    exec(compile(ast.Module(body=body, type_ignores=[]), "earnings_ai_extract", "exec"), ns)

    def fake_call(system, user, max_tokens, model, pin, pout):
        ns["SPENT"][0] += 1.0                               # 호출 1번 = 비용 1 (단위는 의미 없음)
        txt = reply(user) if callable(reply) else reply
        return types.SimpleNamespace(usage=types.SimpleNamespace(input_tokens=1, output_tokens=1),
                                     stop_reason="end_turn", content=[]), txt
    ns["call_claude"] = fake_call
    if sec_get:
        ns["sec_get"] = sec_get
    return types.SimpleNamespace(**ns), ns


def row_expr(key):
    """본문 루프가 일지 한 줄(row)을 만들 때 쓰는 식 하나를 소스에서 그대로 뽑아 함수로 만든다."""
    for node in ast.walk(TREE):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "row" for t in node.targets) \
                and isinstance(node.value, ast.Dict):
            for k, v in zip(node.value.keys, node.value.values):
                if isinstance(k, ast.Constant) and k.value == key:
                    code = compile(ast.Expression(body=v), "row_expr", "eval")
                    return lambda out: eval(code, {}, {"out": out})
    raise AssertionError(f"일지 줄에서 '{key}' 칸을 못 찾음")


# ---------------- 1) 점수 칸 없음 ----------------
def test_current_missing_score_is_recorded_as_neutral_zero():
    """현재 동작(결함): 점수 칸이 없어도 오류가 아니라 0점으로 돌아온다 → 일지에 '관망'으로 남는다."""
    m, _ = load('{"confidence": 3, "rationale": "r"}')
    out, *_ = m.score_release("T", "text")
    assert out["score"] == 0


def test_current_null_score_raises():
    """점수 칸이 null 이면 int(None) 에서 TypeError — 아래 2) 와 같이 일지에 안 남는 쪽으로 간다."""
    m, _ = load('{"score": null, "confidence": 3}')
    with pytest.raises(TypeError):
        m.score_release("T", "text")


def test_missing_confidence_defaults_to_lowest():
    m, _ = load('{"score": 2}')
    out, *_ = m.score_release("T", "text")
    assert out["confidence"] == 1


# ---------------- 2) 점수가 숫자 아님 ----------------
@pytest.mark.parametrize("raw", ['"high"', '"+3 (positive)"', '"3.5"', "[2]"])
def test_current_non_numeric_score_raises_after_the_call_was_paid(raw):
    """현재 동작(결함): 숫자로 못 바꾸는 점수는 예외. 호출 비용은 이미 쓰였다."""
    m, ns = load('{"score": %s, "confidence": 3}' % raw)
    with pytest.raises((ValueError, TypeError)):
        m.score_release("T", "text")
    assert ns["SPENT"][0] == 1.0


def test_numeric_string_and_float_scores_are_accepted():
    m, _ = load('{"score": "4", "confidence": 2.9}')
    out, *_ = m.score_release("T", "text")
    assert (out["score"], out["confidence"]) == (4, 2)       # 소수는 버림(int)


def test_current_main_loop_drops_a_failed_release_without_any_record():
    """현재 동작(결함): 본문 루프는 채점 예외를 잡아 출력만 하고 일지(rows)에 아무것도 남기지 않는다."""
    loop = next(n for n in TREE.body if isinstance(n, ast.For) and "score_release" in ast.unparse(n))
    tries = [n for n in loop.body if isinstance(n, ast.Try)]
    assert tries, "채점 루프에 try 가 없음"
    handlers = [h for t in tries for h in t.handlers]
    outer = [h for h in handlers if ast.unparse(h.type) == "Exception"]
    assert outer, "채점 루프가 Exception 을 잡지 않음"
    for h in outer:
        src = ast.unparse(h)
        assert "rows" not in src and "to_csv" not in src     # 실패한 발표문은 어디에도 기록되지 않는다


def test_current_unrecorded_release_is_found_again_next_run():
    """현재 동작(결함): 다음 실행의 공시 검색은 일지에 있는 접수번호만 건너뛴다 → 실패한 발표문을 다시 찾는다."""
    today = dt.date(2026, 1, 15)
    rec = {"filings": {"recent": {"form": ["8-K", "8-K"], "items": ["2.02", "2.02"],
                                  "accessionNumber": ["ACC-NEW", "ACC-DONE"],
                                  "acceptanceDateTime": ["2026-01-14T16:05:00.000Z", "2026-01-13T16:05:00.000Z"],
                                  "primaryDocument": ["a.htm", "b.htm"]}}}
    journal = pd.DataFrame({"accession": ["ACC-DONE"]})
    m, _ = load(journal=journal, sec_get=lambda url, as_json=False: rec)
    got = [f["accession"] for f in m.find_filings({"0000000001": "T"}, today - dt.timedelta(days=3))]
    assert got == ["ACC-NEW"]                                # 일지에 없는 것은 실패 이력과 상관없이 다시 대상


# ---------------- 3) 위험 표시 칸 형식 ----------------
def test_flags_list_is_joined():
    flags = row_expr("flags")
    assert flags({"flags": ["guidance cut", "one-off gain"]}) == "guidance cut; one-off gain"
    assert flags({"flags": []}) == "" and flags({"flags": None}) == "" and flags({}) == ""


def test_current_flags_string_is_split_into_characters():
    """현재 동작(결함): 목록 대신 글자가 오면 글자 하나하나가 표시 항목이 된다."""
    flags = row_expr("flags")
    assert flags({"flags": "abc"}) == "a; b; c"


def test_current_score_release_passes_flags_through_unchanged():
    m, _ = load('{"score": 1, "confidence": 2, "flags": "abc"}')
    out, *_ = m.score_release("T", "text")
    assert out["flags"] == "abc"                             # 채점 함수에서 형식을 고치지 않는다
