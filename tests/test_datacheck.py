"""자료 품질 검사기(datacheck.py) 시험 — 가짜 표만 쓴다 (실제 자료·수치 없음).

각 검사가 ① 깨끗한 표에서는 0 건 ② 일부러 넣은 문제를 정확한 건수로 찾는지 본다.
"""
import ast
import json
import os
import subprocess
import sys
from datetime import date

import numpy as np
import pandas as pd
import pytest

os.environ.pop("CORE_DIR", None)
os.environ["CORE_SAMPLE"] = "1"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import datacheck as D  # noqa: E402

ASOF = date(2025, 12, 31)


def rep():
    return D.Report()


# ───────── 공통 검사 ─────────
def test_missing_and_duplicates():
    r = rep()
    df = pd.DataFrame({"k": ["a", "b", "b", "c"], "v": [1, None, 2, " "]})
    D.missing(r, "f", df, ["k", "v", "zz"])
    D.duplicates(r, "f", df, ["k"])
    assert r.count("결측") == 2 and r.count("열 없음") == 1 and r.count("중복 행") == 1


def test_dates_holiday_weekend_future_order_and_bad_format():
    r = rep()
    df = pd.DataFrame({"d": ["2025-12-23", "2025-12-25", "2025-12-27", "2026-01-05", "2025-12-22", "nope", None]})
    D.unparseable_dates(r, "f", df, "d")
    D.non_trading(r, "f", df, "d")       # 12-25 성탄절, 12-27 토요일
    D.future(r, "f", df, "d", ASOF)      # 2026-01-05
    D.order(r, "f", df, "d")             # 12-22 가 앞 행들보다 이름
    assert (r.count("날짜 형식 오류"), r.count("휴장일 날짜"), r.count("미래 날짜"), r.count("날짜 역순")) == (1, 2, 1, 1)


def test_not_after_strict_and_loose():
    df = pd.DataFrame({"a": ["2025-01-06", "2025-01-07", "2025-01-08", None],
                       "b": ["2025-01-07", "2025-01-07", "2025-01-07", "2025-01-07"]})
    r = rep()
    D.not_after(r, "f", df, "a", "b")
    assert r.count() == 1                 # 01-08 > 01-07
    r = rep()
    D.not_after(r, "f", df, "a", "b", strict=True)
    assert r.count() == 2                 # 같은 날도 문제 (룩어헤드)


def test_numbers_positive_range_jumps():
    r = rep()
    df = pd.DataFrame({"p": [1.0, 0.0, -2, None], "s": [-5, 6, 2.5, 0], "ret": [10, -60, 51, 50]})
    D.positive(r, "f", df, ["p"])
    D.non_negative(r, "f", df, ["s"])
    D.in_range(r, "f", df, "s", -5, 5, integer=True)
    D.jumps(r, "f", df, ["ret"], limit=50)
    assert r.count("0·음수 가격") == 2 and r.count("음수") == 1
    assert r.count("범위 이탈[-5,5]") == 2                # 6 은 범위 밖, 2.5 는 정수 아님
    assert r.count("급변(절댓값>50%)") == 2


def test_price_jumps_by_key():
    df = pd.DataFrame({"d": ["2025-01-02", "2025-01-03", "2025-01-02", "2025-01-03"],
                       "t": ["A", "A", "B", "B"], "c": [10, 30, 10, 11]})
    r = rep()
    D.price_jumps(r, "f", df, "d", "t", "c", limit=50)
    assert r.count() == 1 and r.issues[0].samples == ["1"]


def test_session_gaps_and_trading_day_count():
    df = pd.DataFrame({"d": ["2025-12-22", "2025-12-23", "2025-12-26", "2025-12-30"]})
    r = rep()
    miss = D.session_gaps(r, "f", df, "d")
    assert miss == ["2025-12-24", "2025-12-29"]          # 12-25 휴장, 주말은 빠진 것으로 안 셈
    assert D.trading_days_between(date(2025, 12, 24), date(2025, 12, 29)) == 2


def test_stale_open_rows():
    df = pd.DataFrame({"d": ["2025-12-01", "2025-12-29", "2025-12-01"], "st": ["open", "open", "done"]})
    r = rep()
    D.stale_open(r, "f", df, "d", (df.st == "open").to_numpy(), ASOF, 5)
    assert r.count() == 1


def test_coverage_threshold():
    r = rep()
    assert D.coverage(r, "f", ["A", "B", "C", "D"], {"A", "B", "C"}, 70) == pytest.approx(75)
    assert r.count() == 0
    D.coverage(r, "f", ["A", "B", "C", "D"], {"A"}, 70)
    assert r.count() == 1


def test_markdown_lists_only_problems_and_has_no_values_beyond_samples():
    r = rep()
    D.duplicates(r, "f", pd.DataFrame({"k": ["a", "a"]}), ["k"])
    D.missing(r, "g", pd.DataFrame({"k": ["a"]}), ["k"])
    md = r.markdown()
    assert "| f | 중복 행 | k | 1 | 2 | 1 |" in md and "| g |" not in md


def test_datacheck_is_not_wired_into_any_workflow():
    """연결은 승인 대상이라 워크플로·도구에서 부르지 않는다 (수동 실행 전용)."""
    for d in (".github/workflows", "tools"):
        for f in os.listdir(os.path.join(ROOT, d)):
            p = os.path.join(ROOT, d, f)
            if os.path.isfile(p):
                assert "datacheck" not in open(p, encoding="utf-8", errors="ignore").read(), f


def test_cli_on_empty_folder_reports_missing_files(tmp_path):
    env = dict(os.environ, CORE_SAMPLE="1")
    env.pop("CORE_DIR", None)
    out = subprocess.run([sys.executable, os.path.join(ROOT, "datacheck.py"), str(tmp_path), "--asof", "2025-12-31"],
                         env=env, capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    assert "파일 없음" in out.stdout


# ───────── earnings-ai 자료 파일 검사 (가짜 폴더) ─────────
def write(tmp, rel, df):
    p = tmp / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)


def fake_repo(tmp):
    j = pd.DataFrame([
        {"accession": "a1", "ticker": "AAA", "cik": "1", "accepted_et": "2025-12-01 08:00", "entry_date": "2025-12-01",
         "rubric_ver": 1, "model": "m", "score": 2, "confidence": 3, "cost_usd": 0.01, "in_tok": 1, "out_tok": 1},
        {"accession": "a2", "ticker": "BBB", "cik": "2", "accepted_et": "2025-12-05 16:05", "entry_date": "2025-12-08",
         "rubric_ver": 1, "model": "m", "score": -1, "confidence": 2, "cost_usd": 0.02, "in_tok": 1, "out_tok": 1}])
    write(tmp, "data/journal.csv", j)
    e = j.assign(status=["완료", "보유중 D+3"], **{"stock_ret%": [3.0, 1.0], "spy_ret%": [1.0, 0.5], "excess%": [2.0, 0.5],
                                              "entry_px": [10.0, 20.0], "last_px": [10.3, 20.2],
                                              "last_date": ["2025-12-05", "2025-12-10"],
                                              "exit_date": ["2025-12-05", "2025-12-11"]})
    write(tmp, "data/evaluation.csv", e)
    write(tmp, "data/shadow.csv", pd.DataFrame([{"accession": "a1", "ticker": "AAA", "cid": "C1", "score": 1,
                                                 "cost_usd": 0.01}]))
    write(tmp, "data/backfill_scores.csv", pd.DataFrame([{"accession": "b1", "ticker": "CCC", "accepted_et": "2025-11-03 07:00",
                                                          "entry_date": "2025-11-03", "rid": "v1", "score": 0, "confidence": 1,
                                                          "cost_usd": 0.01}]))
    (tmp / "data" / "state.json").write_text(json.dumps({"total_cost": 0.05}), encoding="utf-8")
    return j, e


def test_clean_fake_repo_has_no_problems(tmp_path):
    fake_repo(tmp_path)
    r = D.check_repo(str(tmp_path), date(2025, 12, 10))
    assert r.issues == [], r.markdown()


def test_fake_repo_problems_are_found(tmp_path):
    j, e = fake_repo(tmp_path)
    extra = {"accession": "a3", "ticker": "BBB", "cik": "2", "accepted_et": "2025-11-26 11:00", "entry_date": "2025-11-27",
             "rubric_ver": 1, "model": "m", "score": 7, "confidence": 0, "cost_usd": None, "in_tok": 1, "out_tok": 1}
    dup = dict(j.iloc[1], accession="a4")                       # 같은 종목·진입일 두 번 채점
    j2 = pd.concat([j, pd.DataFrame([extra, dup])], ignore_index=True)
    write(tmp_path, "data/journal.csv", j2)
    e2 = pd.concat([e, pd.DataFrame([dict(extra, status="진입대기"), dict(dup, status="완료", **{"stock_ret%": 1.0,
                                     "spy_ret%": 0.0, "excess%": 2.0})])], ignore_index=True)
    write(tmp_path, "data/evaluation.csv", e2)
    (tmp_path / "data" / "state.json").write_text(json.dumps({"total_cost": 0.01}), encoding="utf-8")
    r = D.check_repo(str(tmp_path), date(2025, 12, 10))
    got = {(i.file, i.check): i.count for i in r.issues}
    J = "data/journal.csv"
    assert got[(J, "같은 종목·진입일 중복 채점")] == 1
    assert got[(J, "범위 이탈[-5,5]")] == 1 and got[(J, "범위 이탈[1,5]")] == 1
    assert got[(J, "결측")] == 1                                  # cost_usd
    assert got[(J, "휴장일 날짜")] == 1 and got[(J, "진입일 규칙 불일치")] == 1   # 추수감사절
    assert got[("data/evaluation.csv", "초과수익 재계산 불일치")] == 1
    assert got[("data/evaluation.csv", "진입대기 정체")] == 1
    assert got[("data/state.json", "누적 비용 < 장부 합계")] == 1


def test_expected_entry_and_ranges_follow_the_engine():
    ns = {"dt": __import__("datetime")}
    tree = ast.parse(open(os.path.join(ROOT, "earnings_ai.py"), encoding="utf-8").read())
    src = open(os.path.join(ROOT, "earnings_ai.py"), encoding="utf-8").read()
    assert "np.clip(int(out.get(\"score\", 0)), -5, 5)" in src and "np.clip(int(out.get(\"confidence\", 1)), 1, 5)" in src
    assert D.SCORE_RANGE == (-5, 5) and D.CONF_RANGE == (1, 5)
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "entry_date_for"]
    exec(compile(ast.Module(body=fn, type_ignores=[]), "x", "exec"), ns)
    for d in pd.bdate_range("2026-03-02", "2026-03-31"):          # 휴장일 없는 달에서는 엔진 규칙과 같다
        for hhmm in ("08:00", "12:00", "17:00"):
            t = pd.Timestamp(f"{d.date()} {hhmm}")
            assert D.expected_entry(t) == ns["entry_date_for"](t)
