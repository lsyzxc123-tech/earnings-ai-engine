# -*- coding: utf-8 -*-
"""가격 자료 점검 — 평가(evaluation.csv)를 쓰기 전에 마지막 봉이 빈 종목을 걸러 낸다.

가격 공급처가 마지막 거래일 줄을 날짜만 있고 가격(시가·종가)은 빈 채로 돌려주는 일이 있다.
그대로 계산하면 보유 건의 기준일(last_date)은 그 날짜로 채워지고 종가·수익률은 빈칸이 된다.
여기서는
  1) 끝쪽에 시가나 종가가 빈 줄을 버린다 → 그 종목은 마지막으로 가격이 있는 날 기준으로 계산된다.
  2) 지금 평가 중인 건(마지막 봉까지 닿는 건) 가운데 가격을 못 얻은 비율이 안전 한도를 넘으면
     실행을 실패로 끝낸다(0 아닌 종료 코드). 조용히 빈 성적표를 저장하지 않게 하려는 것이다.

MAX_STALE_FRAC 는 자료 품질 안전 한도다. 매매·채점·승격 기준이 아니다.
"""

MAX_STALE_FRAC = 0.5   # 이 비율을 넘으면 실패 (자료 품질 안전 한도, 전략 수치 아님)
MIN_LIVE = 5           # 평가 중 건수가 이보다 적으면 비율로 실패시키지 않음 (1건 자료 없음으로 매일 실패하는 것 방지)
PRICE_COLS = ("Open", "Close")


def trim_incomplete(px):
    """끝쪽에 시가·종가가 빈 줄을 버린다. (다듬은 가격표, {종목: 버린 날짜들}) 를 돌려준다."""
    out, cut = {}, {}
    for t, d in px.items():
        cols = [c for c in PRICE_COLS if c in d.columns]
        ok = d[cols].notna().all(axis=1) if cols else d.notna().any(axis=1)
        n = len(d)
        while n > 0 and not bool(ok.iloc[n - 1]):
            n -= 1
        if n < len(d):
            cut[t] = list(d.index[n:])
        out[t] = d.iloc[:n]
    return out, cut


def _reaches_cut(d, entry, hold_days, cut_dates):
    """이 건의 마지막 평가 봉이 버린 날짜에 걸리는지 (다듬기 전 가격표 기준)"""
    if not cut_dates:
        return False
    pos = d.index.searchsorted(entry)
    if pos >= len(d):
        return False
    i1 = min(pos + hold_days - 1, len(d) - 1)
    return d.index[i1] in cut_dates


def check(j, px, hold_days, bench="SPY"):
    """가격표를 다듬고, 평가 중인 건 대부분이 가격을 못 얻었으면 SystemExit(실패)를 낸다.

    j: 일지(ticker·entry_date 칸, entry_date 는 날짜형). px: 다듬기 전 {종목: 일봉 표}.
    반환: 다듬은 가격표.
    """
    ref = px.get(bench)
    trimmed, cut = trim_incomplete(px)
    if ref is None or ref.empty:
        return trimmed
    live = stale = 0
    for _, r in j.iterrows():
        spos = ref.index.searchsorted(r["entry_date"])
        if spos >= len(ref) or spos + hold_days - 1 < len(ref) - 1:
            continue                              # 아직 진입 전이거나 이미 끝난 건: 마지막 봉과 무관
        live += 1
        d = px.get(r["ticker"])
        if (d is None or d.empty or _reaches_cut(d, r["entry_date"], hold_days, cut.get(r["ticker"]))
                or _reaches_cut(ref, r["entry_date"], hold_days, cut.get(bench))):
            stale += 1
    if stale:
        print(f"   ⚠️ 가격 결측: 평가 중 {live}건 가운데 {stale}건은 가격 자료가 없거나 마지막 봉이 비어 있음(빈 봉은 직전 가격으로 계산)")
    if live >= MIN_LIVE and stale / live > MAX_STALE_FRAC:
        raise SystemExit(f"가격 결측이 너무 많음: 평가 중 {live}건 가운데 {stale}건 — 평가 파일을 저장하지 않고 실패로 끝냄")
    return trimmed
