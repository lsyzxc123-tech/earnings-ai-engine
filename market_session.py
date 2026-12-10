"""미국 정규장(NYSE) 회차 계산 — 표준 라이브러리만 쓴다. (달력 부분은 chart-ai-engine·swing-lab-engine 과 같은 코드)

earnings 의 '회차' = 정규장 거래일 D 의 장 시작 전 분석 한 번.
그날 장 시작 전까지 나온 실적 발표(전날 장 마감 뒤·당일 장 시작 전 발표 포함)를 D 장 시작 전에 채점하는 것이 정식 처리다.
- 실시간 창: D 의 WINDOW_START(미 동부, SEC EDGAR 접수 시작 시각) ~ D 장 시작 ADMIT_BEFORE_OPEN 전.
  창 밖(장 중·장 마감 뒤·휴장일)에는 누구 실행이든 분석하지 않는다. 창이 지나면 그 회차는 놓친 것으로 남기고 소급하지 않는다.
- 분석 시작이 D 장 시작 START_BEFORE_OPEN 전보다 늦으면 하지 않는다 (대기열에서 늦게 시작한 실행).
- 시각은 전부 미 동부(America/New_York)로 계산한다 (서머타임은 zoneinfo 가 처리).
- 휴장일·조기 폐장은 NYSE 규칙으로 계산한다. 예고 없는 임시 휴장(국장 등)은 SPECIAL_CLOSED 에 적는다.
- 사용: python market_session.py window [--now 2026-12-10T12:37:14Z]
  → 실시간 창 안이면 회차 날짜(YYYY-MM-DD), 밖이면 빈 줄.
  python market_session.py opened <회차> [--now ...] → 그 회차 장이 이미 열렸으면 true
"""
import sys
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
OPEN = time(9, 30)
CLOSE = time(16, 0)
EARLY_CLOSE = time(13, 0)
WINDOW_START = time(6, 0)                   # SEC EDGAR 접수 시작 (미 동부). 이 전엔 그날 회차를 받지 않음
ADMIT_BEFORE_OPEN = timedelta(minutes=30)   # 장 시작 30분 전부터는 새로 받지 않음 (예약 12:37 UTC = 서머타임 08:37 EDT 도 창 안)
START_BEFORE_OPEN = timedelta(minutes=15)   # 분석 시작이 장 시작 15분 전보다 늦으면 하지 않음 (실행은 보통 수 분)
SPECIAL_CLOSED = {date(2025, 1, 9)}   # 예고 없던 임시 휴장 (규칙으로 못 구함)


def _easter(y):
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = (h + l - 7 * m + 114) % 31 + 1
    return date(y, month, day)


def _nth(y, m, weekday, n):
    d = date(y, m, 1)
    d += timedelta(days=(weekday - d.weekday()) % 7)
    return d + timedelta(weeks=n - 1)


def _last(y, m, weekday):
    d = date(y, m + 1, 1) - timedelta(days=1) if m < 12 else date(y, 12, 31)
    return d - timedelta(days=(d.weekday() - weekday) % 7)


def _observed(d):
    """토요일 공휴일은 금요일, 일요일은 월요일에 쉰다."""
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def holidays(y):
    h = set()
    ny = date(y, 1, 1)
    if ny.weekday() == 6:
        h.add(ny + timedelta(days=1))
    elif ny.weekday() < 5:
        h.add(ny)                      # 토요일이면 전년 12-31 에 쉬지 않는다 (NYSE 규칙)
    h.add(_nth(y, 1, 0, 3))            # 마틴 루서 킹 데이
    h.add(_nth(y, 2, 0, 3))            # 대통령의 날
    h.add(_easter(y) - timedelta(days=2))   # 성금요일
    h.add(_last(y, 5, 0))              # 메모리얼 데이
    if y >= 2022:
        h.add(_observed(date(y, 6, 19)))   # 준틴스
    h.add(_observed(date(y, 7, 4)))    # 독립기념일
    h.add(_nth(y, 9, 0, 1))            # 노동절
    h.add(_nth(y, 11, 3, 4))           # 추수감사절
    h.add(_observed(date(y, 12, 25)))  # 성탄절
    return h


def early_closes(y):
    e = {_nth(y, 11, 3, 4) + timedelta(days=1)}   # 추수감사절 다음 날
    j3 = date(y, 7, 3)
    if j3.weekday() <= 3:              # 7-3 이 월~목이면 (금요일이면 대체 휴일이거나 해당 없음)
        e.add(j3)
    c24 = date(y, 12, 24)
    if c24.weekday() <= 3:
        e.add(c24)
    return e - holidays(y)


def is_trading_day(d):
    return d.weekday() < 5 and d not in holidays(d.year) and d not in SPECIAL_CLOSED


def prev_trading_day(d):
    d -= timedelta(days=1)
    while not is_trading_day(d):
        d -= timedelta(days=1)
    return d


def next_trading_day(d):
    d += timedelta(days=1)
    while not is_trading_day(d):
        d += timedelta(days=1)
    return d


def close_at(d):
    return datetime.combine(d, EARLY_CLOSE if d in early_closes(d.year) else CLOSE, ET)


def open_at(d):
    return datetime.combine(d, OPEN, ET)


def bounds(d):
    """회차 d 의 실시간 창 (시작, 끝). 끝 = 게이트가 새 실행을 받는 마지막 시각."""
    return datetime.combine(d, WINDOW_START, ET), open_at(d) - ADMIT_BEFORE_OPEN


def latest_session(now):
    """창이 이미 시작된 가장 최근 거래일 (watchdog 이 점검할 회차)."""
    d = now.astimezone(ET).date()
    if not is_trading_day(d) or bounds(d)[0] > now:
        d = prev_trading_day(d)
    return d


def window(now):
    """now 가 실시간 창 안이면 (회차, 창 시작, 창 끝), 밖이면 None."""
    d = now.astimezone(ET).date()
    if not is_trading_day(d):
        return None
    start, end = bounds(d)
    return (d, start, end) if start <= now < end else None


def too_late(target, now):
    """회차 target 분석을 지금 시작하면 늦은가 (그날 장 시작 START_BEFORE_OPEN 전 이후)."""
    return now >= open_at(date.fromisoformat(target)) - START_BEFORE_OPEN


def opened(target, now):
    """회차 target 장이 이미 열렸나. 열린 뒤 끝난 실행은 '늦은 완료'로 표시한다 (결과는 예전처럼 저장)."""
    return now >= open_at(date.fromisoformat(target))


def mark(state):
    """분석 단계 결과를 워크플로에 알린다 (공개 화면에는 이 낱말만 남음)."""
    import os
    out = os.getenv("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write(f"state={state}\n")


def _parse_now(argv):
    if "--now" in argv:
        v = argv[argv.index("--now") + 1]
        return datetime.fromisoformat(v.replace("Z", "+00:00"))
    return datetime.now(timezone.utc)


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "window":
        w = window(_parse_now(sys.argv))
        print(w[0].isoformat() if w else "")
    elif len(sys.argv) >= 3 and sys.argv[1] == "opened":
        print("true" if opened(sys.argv[2], _parse_now(sys.argv)) else "false")
    else:
        sys.exit("사용: python market_session.py window|opened <회차> [--now ISO시각]")
