"""numcheck 시험 — 합성 문장만 쓴다 (네트워크·키 없음)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numcheck as n


@pytest.mark.parametrize("text,want", [
    ("$1.2 billion", [1.2e9]), ("$3,456 million", [3.456e9]), ("$12.5M", [12.5e6]),
    ("$450 thousand", [450e3]), ("$7.1bn", [7.1e9]), ("$0.85", [0.85]),
    ("net loss of ($1,234)", [-1234.0]), ("loss of -$2.5 million", [-2.5e6]),
    ("$1,234.5 million and $2 billion", [1.2345e9, 2e9]),
])
def test_extract_amounts(text, want):
    assert [v for v, _ in n.extract_amounts(text)] == pytest.approx(want)


def test_table_scale_applies_only_to_bare_numbers():
    src = "(in thousands) Revenue $1,200,000 and a note of $3 million"
    assert n.table_scale(src) == 1e3
    vals = [v for v, _ in n.extract_amounts(src, n.table_scale(src))]
    assert vals == pytest.approx([1.2e9, 3e6])


def test_table_scale_default_one():
    assert n.table_scale("Revenue $5 million") == 1.0
    assert n.table_scale("") == 1.0 and n.table_scale(None) == 1.0


def test_growth_pct_edges():
    assert n.growth_pct(110, 100) == pytest.approx(10)
    assert n.growth_pct(90, -100) is None      # 부호 반전
    assert n.growth_pct(-50, -100) == pytest.approx(50)   # 적자 축소
    assert n.growth_pct(5, 0) is None and n.growth_pct(None, 5) is None


SRC = "Revenue was $2.4 billion. (in millions) Net income $320. Operating income $410."


def test_cross_check_ok_and_unsupported():
    r = n.cross_check("매출 $2.4 billion, 순이익 $320 million", SRC)
    assert r["ok"] == ["$2.4 billion", "$320 million"] and not r["unsupported"]
    r = n.cross_check("영업이익 $999 million", SRC)
    assert r["unsupported"] == ["$999 million"]


def test_cross_check_flags_unit_mistake():
    r = n.cross_check("순이익 $320 billion", SRC)         # 백만을 십억으로 읽음
    assert r["unit_suspect"] == ["$320 billion"] and not r["ok"]


def test_cross_check_rounding_tolerance():
    assert n.cross_check("매출 약 $2.40 billion", "Revenue $2,401 million")["ok"]
    assert n.cross_check("매출 $2.6 billion", "Revenue $2,401 million")["unsupported"]


def test_growth_claim_per_claim_verdicts():
    r = n.check_growth_claims("매출 10% 증가", 110, 100)
    assert r == {"ok": ["10%"], "mismatch": [], "unverified": []}
    assert n.check_growth_claims("매출 25% 증가", 110, 100)["mismatch"] == ["25%"]
    assert n.check_growth_claims("적자 축소", -50, -100) is None
    assert n.check_growth_claims("흑자 전환 150%", 50, -100)["unverified"] == ["150%"]   # 부호 반전은 계산 불가
    assert n.check_growth_claims("매출 -10% 감소", 90, 100)["ok"] == ["-10%"]


def test_growth_claim_mixed_sentence_not_hidden():
    r = n.check_growth_claims("매출 10% 늘고 영업이익은 40% 늘었다", 110, 100)
    assert r["ok"] == ["10%"] and r["mismatch"] == ["40%"]


def test_growth_claim_wrong_direction_signed():
    assert n.check_growth_claims("매출 +10% 증가", 90, 100)["mismatch"] == ["+10%"]
