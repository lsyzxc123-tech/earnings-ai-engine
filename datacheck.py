"""자료 품질 결정론 검사 — 비공개 저장소의 결과·자료 파일을 읽어 문제 건수만 센다.

- 읽기만 한다. 파일을 고치지 않고, 네트워크·API 를 쓰지 않는다.
- 실행 워크플로에는 연결하지 않는다 (수동: python datacheck.py <비공개 저장소 폴더> [--asof YYYY-MM-DD]).
- 출력은 검사 이름·파일·열·건수·예시 행 번호뿐이다. 문턱값은 자료 품질 안전 한도이고 전략 수치가 아니다.
- 날짜 검사는 market_session 의 NYSE 달력(휴장일·주말)을 쓴다.
"""
import os
import sys
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

import market_session as M

JUMP_PCT = 50.0      # 하루·한 구간 수익률 절댓값이 이보다 크면 '급변'으로 센다 (자료 오류 의심 표시용, 전략 수치 아님)
MAX_SAMPLES = 5      # 문제마다 보여 줄 예시 행 수


@dataclass
class Issue:
    file: str
    check: str
    column: str
    count: int
    total: int
    samples: list = field(default_factory=list)


class Report:
    def __init__(self):
        self.issues, self.checked = [], []

    def add(self, file, check, column, bad, total=None, labels=None):
        """bad: bool 배열(문제 행) 또는 건수. 0 건이면 '검사함'으로만 남긴다."""
        if isinstance(bad, (int, np.integer)):
            n, samples = int(bad), []
            total = n if total is None else total
        else:
            bad = np.asarray(bad, dtype=bool)
            n, total = int(bad.sum()), len(bad) if total is None else total
            idx = np.flatnonzero(bad)[:MAX_SAMPLES]
            samples = [str(labels[i]) if labels is not None else int(i) for i in idx]
        self.checked.append((file, check, column))
        if n:
            self.issues.append(Issue(file, check, column, n, int(total), samples))
        return n

    def count(self, check=None, file=None):
        return sum(i.count for i in self.issues if (check is None or i.check == check) and (file is None or i.file == file))

    def markdown(self):
        lines = [f"검사 {len(self.checked)}개 · 문제 {len(self.issues)}종", "",
                 "| 파일 | 검사 | 열 | 건수 | 전체 | 예시(행 번호·값) |", "|---|---|---|---|---|---|"]
        for i in self.issues:
            lines.append(f"| {i.file} | {i.check} | {i.column} | {i.count} | {i.total} | {', '.join(map(str, i.samples))} |")
        return "\n".join(lines)


# ───────── 날짜 도우미 ─────────
def to_dates(s):
    """문자열·시각 → date 배열(못 읽으면 None). 시각이 붙어 있어도 날짜만 본다."""
    d = pd.to_datetime(pd.Series(s), errors="coerce")
    return np.array([x.date() if pd.notna(x) else None for x in d], dtype=object)


def trading_days_between(a, b):
    """a 다음 거래일부터 b 까지 거래일 수 (a<b). a>=b 면 0."""
    n, d = 0, a
    while d < b:
        d = M.next_trading_day(d)
        if d <= b:
            n += 1
    return n


# ───────── 개별 검사 (DataFrame 하나) ─────────
def missing(rep, name, df, cols):
    for c in cols:
        if c not in df.columns:
            rep.add(name, "열 없음", c, 1, 1)
            continue
        v = df[c]
        bad = v.isna() | (v.astype(str).str.strip() == "")
        rep.add(name, "결측", c, bad.to_numpy())


def duplicates(rep, name, df, keys):
    keys = [k for k in keys if k in df.columns]
    if keys:
        bad = df.duplicated(keys, keep="first").to_numpy()
        rep.add(name, "중복 행", "+".join(keys), bad, labels=df.index)


def unparseable_dates(rep, name, df, col):
    raw = df[col]
    d = to_dates(raw)
    bad = np.array([x is None for x in d]) & raw.notna().to_numpy()
    rep.add(name, "날짜 형식 오류", col, bad, labels=df.index)
    return d


def order(rep, name, df, col):
    """덧붙이기 장부: 날짜가 앞 행보다 이르면 역순."""
    d = pd.to_datetime(df[col], errors="coerce")
    bad = (d < d.cummax().shift(1)).to_numpy()
    rep.add(name, "날짜 역순", col, bad, labels=df.index)


def future(rep, name, df, col, asof):
    d = to_dates(df[col])
    bad = np.array([x is not None and x > asof for x in d])
    rep.add(name, "미래 날짜", col, bad, labels=df.index)


def non_trading(rep, name, df, col):
    d = to_dates(df[col])
    bad = np.array([x is not None and not M.is_trading_day(x) for x in d])
    rep.add(name, "휴장일 날짜", col, bad, labels=[f"{i}:{x}" for i, x in zip(df.index, d)])


def not_after(rep, name, df, a, b, strict=False, check="날짜 순서 역전"):
    """a 가 b 보다 늦으면(또는 strict 면 같아도) 문제. 둘 중 하나라도 비면 넘어간다."""
    da, db = to_dates(df[a]), to_dates(df[b])
    bad = np.array([x is not None and y is not None and (x >= y if strict else x > y) for x, y in zip(da, db)])
    rep.add(name, check, f"{a}≤{b}" if not strict else f"{a}<{b}", bad, labels=df.index)


def positive(rep, name, df, cols):
    for c in cols:
        if c in df.columns:
            v = pd.to_numeric(df[c], errors="coerce")
            rep.add(name, "0·음수 가격", c, (v <= 0).to_numpy(), labels=df.index)


def non_negative(rep, name, df, cols):
    for c in cols:
        if c in df.columns:
            v = pd.to_numeric(df[c], errors="coerce")
            rep.add(name, "음수", c, (v < 0).to_numpy(), labels=df.index)


def in_range(rep, name, df, col, lo, hi, integer=False):
    v = pd.to_numeric(df[col], errors="coerce")
    bad = (v < lo) | (v > hi)
    if integer:
        bad = bad | (v.notna() & (v % 1 != 0))
    rep.add(name, f"범위 이탈[{lo},{hi}]", col, bad.to_numpy(), labels=df.index)


def jumps(rep, name, df, cols, limit=JUMP_PCT):
    """퍼센트 수익률 열의 절댓값이 limit 초과면 '급변' (분할·자료 오류 의심 표시)."""
    for c in cols:
        if c in df.columns:
            v = pd.to_numeric(df[c], errors="coerce")
            rep.add(name, f"급변(절댓값>{limit:g}%)", c, (v.abs() > limit).to_numpy(), labels=df.index)


def price_jumps(rep, name, df, date_col, key_col, price_col, limit=JUMP_PCT):
    """같은 키(종목)의 연속 행 가격 변화가 limit% 를 넘으면 급변."""
    d = df[[date_col, key_col, price_col]].copy()
    d["_d"] = pd.to_datetime(d[date_col], errors="coerce")
    d["_p"] = pd.to_numeric(d[price_col], errors="coerce")
    d = d.sort_values([key_col, "_d"])
    chg = d.groupby(key_col)["_p"].pct_change(fill_method=None).abs() * 100
    bad = pd.Series(False, index=df.index)
    bad.loc[chg.index] = (chg > limit).to_numpy()
    rep.add(name, f"가격 급변>{limit:g}%", price_col, bad.to_numpy(), labels=df.index)


def session_gaps(rep, name, df, col, start=None):
    """매일 쌓이는 장부: 처음~마지막 날짜 사이 거래일 중 빠진 회차."""
    d = sorted({x for x in to_dates(df[col]) if x is not None and (start is None or x >= start)})
    if len(d) < 2:
        return []
    have, miss, cur = set(d), [], d[0]
    while cur < d[-1]:
        cur = M.next_trading_day(cur)
        if cur not in have:
            miss.append(cur.isoformat())
    rep.add(name, "빠진 거래일", col, len(miss), trading_days_between(d[0], d[-1]) + 1)
    if miss:
        rep.issues[-1].samples = miss[:MAX_SAMPLES]
    return miss


def stale_open(rep, name, df, date_col, open_mask, asof, max_days, check="미완료 정체"):
    """open_mask 행(아직 안 끝난 행) 중 date_col 뒤로 거래일 max_days 를 넘긴 행."""
    d = to_dates(df[date_col])
    m = np.asarray(open_mask, dtype=bool)
    bad = np.array([bool(o) and x is not None and trading_days_between(x, asof) > max_days for o, x in zip(m, d)])
    rep.add(name, check, date_col, bad, labels=[f"{i}:{x}" for i, x in zip(df.index, d)])
    return bad


def coverage(rep, name, universe, have, min_pct, check="커버리지 부족"):
    """universe 중 have 에 있는 비율(%). min_pct 미만이면 문제 1건으로 남긴다."""
    u = list(dict.fromkeys(universe))
    hit = sum(t in have for t in u)
    pct = hit / len(u) * 100 if u else 0.0
    rep.add(name, f"{check}<{min_pct:g}%", f"{pct:.1f}%", int(pct < min_pct), len(u))
    return pct


def read_csv(root, rel):
    path = os.path.join(root, rel)
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, dtype=object, compression="infer")


def parse_args(argv):
    root = argv[1] if len(argv) > 1 and not argv[1].startswith("--") else "."
    asof = date.today()
    if "--asof" in argv:
        asof = date.fromisoformat(argv[argv.index("--asof") + 1])
    return root, asof


# ───────── earnings-ai 비공개 저장소 자료 파일 ─────────
import datetime as dt
import json

SCORE_RANGE, CONF_RANGE = (-5, 5), (1, 5)   # earnings_ai.score_release 가 자르는 범위와 같다 (시험이 확인)
PENDING_MAX_DAYS = 2   # '진입대기'가 진입일 뒤로 이 거래일 수를 넘기면 정체 (자료 품질 표시용)


def expected_entry(accepted):
    """발표 시각(미 동부) → 진입일: 거래일 장 시작 전이면 그날, 아니면 다음 거래일 (NYSE 휴장일 반영)."""
    d = accepted.date()
    if M.is_trading_day(d) and accepted.time() < dt.time(9, 30):
        return d
    return M.next_trading_day(d)


def entry_rule(rep, name, df):
    acc = pd.to_datetime(df["accepted_et"], errors="coerce")
    got = to_dates(df["entry_date"])
    bad = np.array([pd.notna(a) and g is not None and g != expected_entry(a) for a, g in zip(acc, got)])
    rep.add(name, "진입일 규칙 불일치", "entry_date", bad, labels=[f"{i}:{g}" for i, g in zip(df.index, got)])


def scores(rep, name, df, score_cols=("score",), conf_cols=("confidence",)):
    for c in score_cols:
        if c in df.columns:
            in_range(rep, name, df, c, *SCORE_RANGE, integer=True)
    for c in conf_cols:
        if c in df.columns:
            in_range(rep, name, df, c, *CONF_RANGE, integer=True)


def check_journal(rep, j, asof):
    n = "data/journal.csv"
    missing(rep, n, j, ["accession", "ticker", "accepted_et", "entry_date", "model", "score", "confidence", "cost_usd"])
    duplicates(rep, n, j, ["accession"])
    rep.add(n, "같은 종목·진입일 중복 채점", "ticker+entry_date", j.duplicated(["ticker", "entry_date"]).to_numpy(),
            labels=j.index)
    scores(rep, n, j)
    non_negative(rep, n, j, ["cost_usd", "in_tok", "out_tok"])
    unparseable_dates(rep, n, j, "accepted_et")
    future(rep, n, j, "accepted_et", asof)
    non_trading(rep, n, j, "entry_date")
    not_after(rep, n, j, "accepted_et", "entry_date", check="진입일이 발표보다 이름")
    entry_rule(rep, n, j)


def check_evaluation(rep, e, j, asof):
    n = "data/evaluation.csv"
    duplicates(rep, n, e, ["accession"])
    if j is not None:
        rep.add(n, "일지와 건수·키 다름", "accession", len(set(e.accession) ^ set(j.accession)), len(j))
    st = e.status.astype(str)
    done = (st == "완료").to_numpy()
    sr, mr, ex = (pd.to_numeric(e[c], errors="coerce") for c in ("stock_ret%", "spy_ret%", "excess%"))
    rep.add(n, "완료인데 수익률 빔", "excess%", done & ex.isna().to_numpy(), labels=e.index)
    rep.add(n, "초과수익 재계산 불일치", "excess%", ((sr - mr - ex).abs() > 0.011).to_numpy(), labels=e.index)
    jumps(rep, n, e, ["stock_ret%", "spy_ret%", "excess%"])
    positive(rep, n, e, ["entry_px", "last_px"])
    not_after(rep, n, e, "entry_date", "last_date")
    exit_done = e[done]
    non_trading(rep, n + "(완료)", exit_done, "exit_date")
    stale_open(rep, n, e, "entry_date", (st == "진입대기").to_numpy(), asof, PENDING_MAX_DAYS, check="진입대기 정체")


def check_scored(rep, n, df, keys, j=None):
    missing(rep, n, df, ["accession", "ticker", "score", "cost_usd"])
    duplicates(rep, n, df, keys)
    scores(rep, n, df, score_cols=("score", "haiku_score"))
    non_negative(rep, n, df, ["cost_usd", "haiku_cost_usd"])
    if "entry_date" in df.columns:
        non_trading(rep, n, df, "entry_date")
        entry_rule(rep, n, df)
    if j is not None:
        rep.add(n, "일지에 없는 발표", "accession", (~df.accession.isin(set(j.accession))).to_numpy(), labels=df.index)


def check_cost_total(rep, root, parts):
    """state.json 누적 비용(실패한 호출 포함)은 그 비용을 더하는 장부들(일지·그림자·백필·중형주)의 cost_usd 합보다
    작을 수 없다. 작으면 행별 비용이 부풀었거나 누적 비용이 빠진 것이다."""
    path = os.path.join(root, "data", "state.json")
    if not os.path.exists(path):
        return
    total = float(json.load(open(path, encoding="utf-8")).get("total_cost", 0))
    ledger = sum(pd.to_numeric(p["cost_usd"], errors="coerce").sum() for p in parts if p is not None)
    rep.add("data/state.json", "누적 비용 < 장부 합계", "total_cost", int(total + 0.01 < ledger), 1)
    return total, ledger


def check_repo(root, asof):
    rep = Report()
    j = read_csv(root, "data/journal.csv")
    if j is None:
        rep.add("data/journal.csv", "파일 없음", "-", 1, 1)
    else:
        check_journal(rep, j, asof)
    e = read_csv(root, "data/evaluation.csv")
    if e is not None:
        check_evaluation(rep, e, j, asof)
    sh = read_csv(root, "data/shadow.csv")
    if sh is not None:
        check_scored(rep, "data/shadow.csv", sh, ["accession", "cid"], j)
    for rel in ("data/backfill_scores.csv", "data/midcap_scores.csv"):
        d = read_csv(root, rel)
        if d is not None:
            check_scored(rep, rel, d, ["accession", "rid"])
    mc = read_csv(root, "data/model_compare.csv")
    if mc is not None:
        check_scored(rep, "data/model_compare.csv", mc, ["accession", "model"], j)
    check_cost_total(rep, root, [j, sh] + [read_csv(root, r) for r in ("data/backfill_scores.csv", "data/midcap_scores.csv")])
    return rep


if __name__ == "__main__":
    root, asof = parse_args(sys.argv)
    print(check_repo(root, asof).markdown())
