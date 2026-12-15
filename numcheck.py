"""실적 발표문 수치 정합성 검사 도구 (순수 함수, 네트워크·키·비공개 값 없음).

AI 가 낸 설명문의 금액·증감률이 원본 발표문과 맞는지, 단위(천·백만·십억)를 잘못 읽지 않았는지 확인한다.
아직 실행 흐름(earnings_ai.py)에는 연결하지 않는다. 연결은 실행 동작이 바뀌므로 별도 승인 뒤에 한다.
"""
import re

SCALE = {"thousand": 1e3, "thousands": 1e3, "k": 1e3,
         "million": 1e6, "millions": 1e6, "mm": 1e6, "mn": 1e6, "m": 1e6,
         "billion": 1e9, "billions": 1e9, "bn": 1e9, "b": 1e9,
         "trillion": 1e12, "trillions": 1e12, "t": 1e12}

_AMT = re.compile(
    r"(?P<neg>\()?\s*(?P<sign>[-−–])?\s*\$\s*(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s*(?P<unit>trillions?|billions?|millions?|thousands?|bn|mm|mn|[kmbt])\b)?(?P<close>\))?",
    re.I)
_TABLE_SCALE = re.compile(r"\(?\s*(?:dollars\s+)?in\s+(thousands|millions|billions)\b|\$\s*in\s+(thousands|millions|billions)", re.I)
_PCT = re.compile(r"(?P<sign>[-−–+])?\s*(?P<num>\d+(?:\.\d+)?)\s*%")


def table_scale(text):
    """표 머리말('in thousands' 등)에서 단위 배수를 찾는다. 없으면 1."""
    m = _TABLE_SCALE.search(text or "")
    if not m:
        return 1.0
    return SCALE[(m.group(1) or m.group(2)).lower()]


def extract_amounts(text, default_scale=1.0):
    """글에서 달러 금액을 뽑아 (값, 원문) 목록으로 돌려준다.
    단위 말(million 등)이 붙으면 그 배수, 없으면 default_scale(표 머리말)을 쓴다. 괄호·마이너스는 음수."""
    out = []
    for m in _AMT.finditer(text or ""):
        v = float(m.group("num").replace(",", ""))
        unit = m.group("unit")
        v *= SCALE[unit.lower()] if unit else default_scale
        if m.group("sign") or (m.group("neg") and m.group("close")):
            v = -v
        out.append((v, m.group(0).strip()))
    return out


def growth_pct(cur, prior):
    """전년(또는 전분기) 대비 증감률(%). 기준값이 0이거나 부호가 반대면 의미가 없어 None."""
    if prior in (None, 0) or cur is None:
        return None
    if (prior < 0) != (cur < 0) and cur != 0:
        return None
    return (cur - prior) / abs(prior) * 100


def _close(a, b, rel):
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-12)


def cross_check(claim_text, source_text, rel_tol=0.005):
    """AI 설명문 속 금액이 원문에 있는지 확인한다.
    돌려주는 값: {"ok": [...], "unit_suspect": [...], "unsupported": [...]}
      ok            원문에 같은 값이 있음
      unit_suspect  값이 ×1000 배수로만 원문과 맞음 (천/백만 단위를 잘못 읽었을 가능성)
      unsupported   원문에서 찾지 못함 (반올림 오차 rel_tol 밖)
    """
    src_scale = table_scale(source_text)
    src = [v for v, _ in extract_amounts(source_text, src_scale)]
    res = {"ok": [], "unit_suspect": [], "unsupported": []}
    for v, raw in extract_amounts(claim_text):
        if any(_close(v, s, rel_tol) for s in src):
            res["ok"].append(raw)
        elif any(_close(v * k, s, rel_tol) or _close(v / k, s, rel_tol) for s in src for k in (1e3, 1e6)):
            res["unit_suspect"].append(raw)
        else:
            res["unsupported"].append(raw)
    return res


def check_growth_claims(claim_text, cur, prior, abs_tol=0.6):
    """설명문 속 퍼센트를 하나씩 따로 판정한다 (한 문장에 맞는 것과 틀린 것이 섞여도 틀린 것이 드러난다).
    돌려주는 값: 퍼센트가 없으면 None, 있으면
      {"ok": [...], "mismatch": [...], "unverified": [...]}   (각 항목은 원문 조각)
      ok          계산값과 abs_tol(%p) 안에서 일치 (부호 없는 퍼센트는 크기만 비교)
      mismatch    계산값과 다름 (부호를 적었는데 방향이 반대인 경우 포함)
      unverified  기준값 0·부호 반전 등으로 계산 자체가 불가
    """
    claims = [(m.group(0).strip(), m.group("sign"), float(m.group("num"))) for m in _PCT.finditer(claim_text or "")]
    if not claims:
        return None
    g = growth_pct(cur, prior)
    res = {"ok": [], "mismatch": [], "unverified": []}
    for raw, sign, v in claims:
        if g is None:
            res["unverified"].append(raw)
            continue
        if sign:
            p = -v if sign in ("-", "−", "–") else v
            good = abs(p - g) <= abs_tol
        else:
            good = abs(v - abs(g)) <= abs_tol
        res["ok" if good else "mismatch"].append(raw)
    return res
