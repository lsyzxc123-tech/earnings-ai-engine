"""서머타임(미 동부 DST) 전환 주 회귀 시험 — 실행 동작은 바꾸지 않고 지금 동작을 고정한다 (GPT 12-11 재검토 P2).
예약은 UTC 고정이라 서머타임 기간엔 장 시작까지 여유가 1시간 줄어든다. 전환 주 앞뒤 거래일에서
예약 시각이 창 안인지, 창 끝·늦음 기준·장 시작 판정이 미 동부 시각 기준으로 정확히 1시간 옮겨 가는지,
점검(watchdog) 시각이 창 뒤인지 본다. 실제 GitHub·SEC·시세·AI 호출 없음."""
import os
import re
import sys
from datetime import date, datetime, timedelta, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import market_session as M  # noqa: E402

UTC = timezone.utc
# (서머타임 시작 일요일, 끝 일요일) — 3월 둘째·11월 첫째 일요일
TRANSITIONS = [(date(2026, 3, 8), date(2026, 11, 1)), (date(2027, 3, 14), date(2027, 11, 7)), (date(2028, 3, 12), date(2028, 11, 5))]


def cron_utc(wf):
    s = open(os.path.join(ROOT, ".github", "workflows", wf), encoding="utf-8").read()
    m = re.search(r'cron: "(\d+) (\d+) \* \* 1-5"', s)
    assert m, wf
    return int(m.group(2)), int(m.group(1))


def at(d, hm, sec=0):
    return datetime(d.year, d.month, d.day, hm[0], hm[1], sec, tzinfo=UTC)


def is_edt(d):
    return M.open_at(d).utcoffset() == timedelta(hours=-4)


def days_around(sunday, n=5):
    out, d = [], sunday - timedelta(days=n + 2)
    while d <= sunday + timedelta(days=n + 2):
        if M.is_trading_day(d):
            out.append(d)
        d += timedelta(days=1)
    return out


def test_transition_dates_are_the_zoneinfo_ones():
    for start, end in TRANSITIONS:
        assert start.weekday() == 6 and end.weekday() == 6
        assert not is_edt(start - timedelta(days=2)) and is_edt(start + timedelta(days=1)), start
        assert is_edt(end - timedelta(days=2)) and not is_edt(end + timedelta(days=1)), end


def test_daily_schedule_is_inside_the_window_on_both_sides_of_every_switch():
    sched = cron_utc("daily.yml")
    for start, end in TRANSITIONS:
        for d in days_around(start) + days_around(end):
            for sec in (14, 27):          # 외부 예약은 +14~27초에 부른다
                w = M.window(at(d, sched, sec))
                assert w and w[0] == d, (d, sec)
                assert not M.too_late(d.isoformat(), at(d, sched, sec)), d
                assert not M.opened(d.isoformat(), at(d, sched, sec)), d


def test_window_end_late_cutoff_and_open_move_by_exactly_one_hour():
    for start, end in TRANSITIONS:
        for sunday in (start, end):
            before = [d for d in days_around(sunday) if d < sunday][-1]
            after = [d for d in days_around(sunday) if d > sunday][0]
            utc_time = lambda x: x.astimezone(UTC).time()
            for f in (lambda d: M.open_at(d), lambda d: M.bounds(d)[1], lambda d: M.bounds(d)[0],
                      lambda d: M.open_at(d) - M.START_BEFORE_OPEN):
                b, a = f(before).astimezone(UTC), f(after).astimezone(UTC)
                shift = (datetime.combine(date.min, utc_time(a)) - datetime.combine(date.min, utc_time(b)))
                assert abs(shift) == timedelta(hours=1), (sunday, before, after, b, a)
                assert (shift < timedelta(0)) == (sunday == start), sunday   # 3월: UTC 로 1시간 당겨짐, 11월: 늦춰짐


def test_summer_margin_is_the_tight_one_and_still_positive():
    """여름 여유 = 예약 → '늦음' 기준(장 시작 START_BEFORE_OPEN 전). 겨울보다 정확히 1시간 짧고 0 보다 커야 한다.
    이 값이 0 이하가 되는 예약 변경은 여름에 모든 회차를 늦음으로 만든다."""
    sched = cron_utc("daily.yml")
    for start, end in TRANSITIONS:
        summer = [d for d in days_around(start) if d > start][0]
        winter = [d for d in days_around(end) if d > end][0]
        m_s = M.open_at(summer) - M.START_BEFORE_OPEN - at(summer, sched)
        m_w = M.open_at(winter) - M.START_BEFORE_OPEN - at(winter, sched)
        assert m_w - m_s == timedelta(hours=1), (summer, winter)
        assert m_s > timedelta(0), summer


def test_open_boundary_exact_on_switch_weeks():
    for start, end in TRANSITIONS:
        for d in days_around(start) + days_around(end):
            o = M.open_at(d).astimezone(UTC)
            assert o.minute == 30 and o.hour == (13 if is_edt(d) else 14), d
            assert not M.opened(d.isoformat(), o - timedelta(seconds=1))
            assert M.opened(d.isoformat(), o)


def test_watchdog_runs_after_the_window_and_checks_the_same_session():
    """점검 예약은 창이 닫힌 뒤 (다시 걸지 않고 알림만) — 서머타임 양쪽 모두. 점검하는 회차는 그날."""
    wd, sched = cron_utc("watchdog.yml"), cron_utc("daily.yml")
    for start, end in TRANSITIONS:
        for d in days_around(start) + days_around(end):
            assert M.window(at(d, wd)) is None, d
            assert M.latest_session(at(d, wd)) == d, d
            assert at(d, wd) > at(d, sched)


def test_monday_after_switch_and_holiday_monday():
    # 2027-03-15(월, 서머타임 첫 거래일): 전날 일요일 UTC 늦은 시각은 회차가 아님, 월요일 예약은 그날 회차
    assert M.window(datetime(2027, 3, 14, 23, 0, tzinfo=UTC)) is None
    assert M.latest_session(datetime(2027, 3, 15, 9, 0, tzinfo=UTC)) == date(2027, 3, 12)   # 05:00 EDT: 창 전 → 금요일
    assert M.latest_session(datetime(2027, 3, 15, 10, 0, tzinfo=UTC)) == date(2027, 3, 15)  # 06:00 EDT: 창 시작
    # 2026-11-02(월, 표준시 첫 거래일)
    assert M.latest_session(datetime(2026, 11, 2, 10, 59, tzinfo=UTC)) == date(2026, 10, 30)
    assert M.latest_session(datetime(2026, 11, 2, 11, 0, tzinfo=UTC)) == date(2026, 11, 2)
