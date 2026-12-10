"""회차(미국 거래일 장 시작 전) 기준 실행 문·점검 시험. 실제 GitHub·SEC·시세·AI 호출 없음.
chart-ai-engine·swing-lab-engine 의 같은 이름 시험을 earnings 회차(장 시작 전 창)에 맞춰 옮긴 것."""
import json
import os
import re
import stat
import subprocess
import sys
from datetime import date, datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import market_session as M  # noqa: E402
import gate as G  # noqa: E402

WF = "daily.yml"
JOB = "run"
SCHED = "12:37"   # daily.yml 예약 시각 (UTC). 외부 예약도 이 시각 +14~27초에 부른다


def t(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def d(s):
    return date.fromisoformat(s)


# ───────── 달력 (NYSE 공식 발표 2026~2028 과 대조, chart·swing 과 같은 코드) ─────────
OFFICIAL_HOLIDAYS = {
    2026: ["2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19",
           "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25"],
    2027: ["2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18",
           "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24"],
    2028: ["2028-01-17", "2028-02-21", "2028-04-14", "2028-05-29", "2028-06-19", "2028-07-04",
           "2028-09-04", "2028-11-23", "2028-12-25"],
}
OFFICIAL_EARLY = {2026: ["2026-11-27", "2026-12-24"], 2027: ["2027-11-26"], 2028: ["2028-07-03", "2028-11-24"]}


def test_holidays_match_official_calendar():
    for y, days in OFFICIAL_HOLIDAYS.items():
        assert M.holidays(y) == {d(x) for x in days}, y


def test_early_closes_match_official_calendar():
    for y, days in OFFICIAL_EARLY.items():
        assert M.early_closes(y) == {d(x) for x in days}, y


def test_calendar_code_is_same_as_chart_and_swing():
    # 달력 계산은 세 엔진이 같아야 한다 (한쪽만 고치면 회차가 어긋남). 형제 저장소가 옆에 있을 때만 대조
    mine = open(os.path.join(ROOT, "market_session.py"), encoding="utf-8").read()
    cut = lambda s: s[s.index("def _easter("):s.index("def close_at(")]
    for sib in ("chart-ai-engine", "swing-lab-engine"):
        p = os.path.join(ROOT, "..", sib, "market_session.py")
        if os.path.exists(p):
            assert cut(open(p, encoding="utf-8").read()) == cut(mine), sib


def test_special_closure_is_not_a_trading_day():
    assert not M.is_trading_day(d("2025-01-09"))


def test_open_time_follows_daylight_saving():
    assert M.open_at(d("2026-03-06")).astimezone(timezone.utc).hour == 14   # 09:30 EST = 14:30 UTC
    assert M.open_at(d("2026-03-09")).astimezone(timezone.utc).hour == 13   # 09:30 EDT = 13:30 UTC


# ───────── 실시간 창 (장 시작 전) ─────────
def s(now):
    w = M.window(t(now))
    return w[0].isoformat() if w else None


def test_schedule_time_is_inside_window_all_year():
    # 예약 12:37 UTC = 07:37 EST / 08:37 EDT. 1년 내내 거래일이면 그날 회차 창 안이어야 함
    dd = d("2026-01-01")
    while dd.year == 2026:
        if M.is_trading_day(dd):
            assert s(f"{dd}T{SCHED}:14Z") == dd.isoformat(), dd
            assert s(f"{dd}T{SCHED}:27Z") == dd.isoformat(), dd
        dd = date.fromordinal(dd.toordinal() + 1)


def test_window_bounds_winter_and_summer():
    assert s("2026-12-10T10:59:00Z") is None             # 05:59 EST: EDGAR 접수 전
    assert s("2026-12-10T11:00:00Z") == "2026-12-10"     # 06:00 EST
    assert s("2026-12-10T13:59:00Z") == "2026-12-10"
    assert s("2026-12-10T14:00:00Z") is None             # 장 시작(14:30 UTC) 30분 전부터 안 받음
    assert s("2026-07-02T10:00:00Z") == "2026-07-02"     # 06:00 EDT
    assert s("2026-07-02T12:59:00Z") == "2026-07-02"
    assert s("2026-07-02T13:00:00Z") is None             # 09:30 EDT 30분 전


def test_window_closed_during_and_after_session():
    assert s("2026-12-10T16:00:00Z") is None             # 장 중
    assert s("2026-12-10T21:08:00Z") is None             # 장 마감 뒤 (12-04 처럼 늦게 뜬 예약)
    assert s("2026-12-11T02:29:00Z") is None             # 다음 UTC 날짜로 넘어간 늦은 예약 (12-08 처럼)


def test_window_closed_on_weekend_and_holiday():
    assert s("2026-12-12T12:37:00Z") is None             # 토요일
    assert s("2026-12-25T12:37:00Z") is None             # 성탄절 (평일 예약이지만 휴장)
    assert s("2026-11-27T12:37:00Z") == "2026-11-27"     # 조기 폐장일도 장 시작은 같음


# ───────── 결함 재현: UTC 날짜 1회 판정 (예전 external_gate.sh) ─────────
def old_gate(now, prior):
    """예전 문: 예약·외부 호출이면, 같은 UTC 날짜에 성공했거나 도는 실행이 있으면 닫음."""
    day = now[:10]
    return not any(p[:10] == day for p in prior)


# 공개 실행 이력(Actions 메타데이터)에서 옮긴 실제 순서. 모두 run 작업 성공 = 분석이 실제로 돈 실행
HISTORY_1204 = ["2026-12-04T08:07:01Z"]   # 12-03 12:37 예약이 19.5시간 늦게 뜸 (다음 UTC 날짜)
HISTORY_1208 = ["2026-12-08T02:29:47Z"]   # 12-07 12:37 예약이 약 14시간 늦게 뜸 (다음 UTC 날짜)


def test_reproduce_old_gate_defect_2026_12_04_and_12_08():
    # 예전 문: 늦은 예약이 다음 UTC 날짜를 '소진' → 그날 장 시작 전 정식 외부 호출이 건너뜀 (실제 이력과 같음)
    assert old_gate("2026-12-04T08:07:01Z", []) is True
    assert old_gate("2026-12-04T12:37:14Z", HISTORY_1204) is False
    assert old_gate("2026-12-08T02:29:47Z", []) is True
    assert old_gate("2026-12-08T12:37:15Z", HISTORY_1208) is False


def test_new_gate_fixes_2026_12_04_and_12_08():
    # 새 문: 늦은 예약은 창 밖이라 분석 안 함(소급 X), 장 시작 전 정식 호출은 그날 회차로 처리
    assert go("schedule", "", [], now=t("2026-12-04T08:07:01Z")) == (False, "")
    assert go("workflow_dispatch", "external", [], now=t("2026-12-04T12:37:14Z")) == (True, "2026-12-04")
    assert go("schedule", "", [], now=t("2026-12-08T02:29:47Z")) == (False, "")
    assert go("workflow_dispatch", "external", [], now=t("2026-12-08T12:37:15Z")) == (True, "2026-12-08")
    assert go("schedule", "", [], now=t("2026-12-08T23:43:42Z")) == (False, "")   # 같은 날 밤 늦은 예약


# ───────── 작업 목록 → 상태 ─────────
def job(session, status="completed", conclusion="success", steps=()):
    return {"name": f"{JOB} {session}" if session is not None else f"{JOB} ", "status": status,
            "conclusion": conclusion, "steps": [{"name": n, "conclusion": c} for n, c in steps]}


GATE = {"name": "gate", "status": "completed", "conclusion": "success", "steps": []}
ON_TIME = [(G.DONE_STEP, "success"), (G.TIME_STEP, "success"), (G.LATE_STEP, "skipped")]   # 정상 완료 표시 묶음
S = "2026-12-10"
NOW = t(f"{S}T{SCHED}:14Z")


def test_classify_states():
    done = job(S, steps=[("실적 발표 분석", "success")] + ON_TIME)
    assert G.classify([GATE, done], JOB, S) == "SUCCESS"
    late = job(S, steps=[(G.DONE_STEP, "success"), (G.LATE_STEP, "success")])
    assert G.classify([GATE, late], JOB, S) == "LATE"
    part = job(S, steps=[("회차 시각 확인", "failure"), (G.DONE_STEP, "success")])
    assert G.classify([GATE, part], JOB, S) == "PARTIAL"
    nr = job(S, steps=[(G.DONE_STEP, "skipped"), (G.NOT_READY_STEP, "success")])
    assert G.classify([GATE, nr], JOB, S) == "NOT_READY"
    assert G.classify([GATE, job(None, conclusion="skipped")], JOB, S) == "SKIPPED"   # 게이트만 통과, 본 작업 건너뜀
    assert G.classify([GATE], JOB, S) == "SKIPPED"
    assert G.classify([GATE, {"name": "run", "status": "completed", "conclusion": "success", "steps": []}],
                      JOB, S) == "SKIPPED"   # 이 수정 전 형식(회차 이름 없음)은 이 회차 처리로 세지 않음
    assert G.classify([GATE, job(S, status="in_progress", conclusion=None)], JOB, S) == "RUNNING"
    assert G.classify([GATE, job(S, conclusion="failure")], JOB, S) == "FAILED"
    assert G.classify([GATE, job(S, conclusion="cancelled")], JOB, S) == "FAILED"
    assert G.classify([GATE, job(S, conclusion="timed_out")], JOB, S) == "FAILED"
    assert G.classify([GATE, job(S, steps=[("실적 발표 분석", "success")])], JOB, S) == "FAILED"  # 완료 표시 없음
    assert G.classify([GATE, job("2026-12-09", steps=ON_TIME)], JOB, S) == "SKIPPED"  # 다른 회차


# ───────── 실행 문 판정 ─────────
def go(event, via, states, autorun="true", now=NOW):
    return G.decide(event, via, autorun, now, states)[:2]


def test_gate_normal_schedule_and_external():
    assert go("schedule", "", []) == (True, S)
    assert go("workflow_dispatch", "external", []) == (True, S)


def test_gate_blocks_duplicate_and_concurrent():
    for done in ("SUCCESS", "PARTIAL", "LATE"):
        assert go("workflow_dispatch", "external", [done]) == (False, S)
        assert go("schedule", "", [done]) == (False, S)
    assert go("schedule", "", ["RUNNING"]) == (False, S)


def test_external_and_github_schedule_same_minute_runs_once():
    # 외부 예약(12:37:14~27)과 GitHub 예약이 같이 와도: 앞 실행이 처리 중이거나 끝났으면 뒤 실행은 건너뜀
    first = go("workflow_dispatch", "external", [], now=t(f"{S}T{SCHED}:14Z"))
    second_running = go("schedule", "", ["RUNNING"], now=t(f"{S}T{SCHED}:27Z"))
    second_after = go("schedule", "", ["SUCCESS"], now=t(f"{S}T12:45:00Z"))
    assert first == (True, S) and second_running == (False, S) and second_after == (False, S)


def test_manual_diagnosis_does_not_block_schedule():
    assert go("schedule", "", ["NOT_READY", "SKIPPED"]) == (True, S)


def test_manual_normal_run_counts_as_done():
    assert go("schedule", "", ["SUCCESS"]) == (False, S)


def test_gate_skipped_runs_do_not_count():
    assert go("workflow_dispatch", "external", ["SKIPPED"] * 30) == (True, S)


def test_retry_after_failure_is_capped():
    assert go("schedule", "", ["FAILED"]) == (True, S)
    assert go("schedule", "", ["FAILED"] * (G.FAIL_LIMIT - 1)) == (True, S)
    assert go("schedule", "", ["FAILED"] * G.FAIL_LIMIT) == (False, S)
    assert go("schedule", "", ["NOT_READY"] * G.NOT_READY_LIMIT) == (False, S)


def test_autorun_off_blocks_scheduled_but_not_manual():
    assert go("schedule", "", [], autorun="") == (False, "")
    assert go("workflow_dispatch", "external", [], autorun="false") == (False, "")
    assert go("workflow_dispatch", "", [], autorun="") == (True, S)


def test_outside_window_blocks_everyone():
    for now in ("2026-12-10T15:00:00Z", "2026-12-10T21:30:00Z", "2026-12-11T02:00:00Z", "2026-12-25T12:37:00Z"):
        assert go("workflow_dispatch", "", [], now=t(now)) == (False, "")
        assert go("schedule", "", [], now=t(now)) == (False, "")


def test_summarize_states():
    c = G.tally
    assert G.summarize(c([]), True) == "NOT_RUN"
    assert G.summarize(c(["SKIPPED"]), True) == "SKIPPED"
    assert G.summarize(c(["SKIPPED", "NOT_READY"]), True) == "NOT_READY"
    assert G.summarize(c(["FAILED", "SKIPPED"]), True) == "FAILED"
    assert G.summarize(c(["FAILED"] * G.FAIL_LIMIT), True) == "BLOCKED"
    assert G.summarize(c(["FAILED", "SUCCESS"]), True) == "SUCCESS"
    assert G.summarize(c(["FAILED", "LATE"]), True) == "LATE"


def test_repeated_requests_cause_at_most_fail_limit_costly_runs():
    # 반복 호출(12-09 같은 수십 회)이 몰려도: 분석까지 가는 실행은 회차당 실패 FAIL_LIMIT 번 또는 성공 1번이 상한
    states, executed = [], 0
    for _ in range(68):
        ok, _s = go("workflow_dispatch", "", states)
        if ok:
            executed += 1
            states.append("FAILED")
        else:
            states.append("SKIPPED")
    assert executed == G.FAIL_LIMIT
    states, executed = [], 0
    for _ in range(68):
        ok, _s = go("workflow_dispatch", "external", states)
        executed += ok
        states.append("SUCCESS" if ok else "SKIPPED")
    assert executed == 1


# ───────── 분석 시작 늦음·장 시작 뒤 완료 ─────────
def test_too_late_and_opened():
    assert not M.too_late(S, t("2026-12-10T14:14:59Z"))
    assert M.too_late(S, t("2026-12-10T14:15:00Z"))     # 장 시작 15분 전 이후 시작 = 하지 않음
    assert not M.opened(S, t("2026-12-10T14:29:59Z"))
    assert M.opened(S, t("2026-12-10T14:30:00Z"))
    assert M.too_late("2026-07-02", t("2026-07-02T13:15:00Z")) and not M.too_late("2026-07-02", t("2026-07-02T13:14:00Z"))


def test_gate_passed_near_window_end_but_analysis_late_is_refused():
    assert go("schedule", "", [], now=t("2026-12-10T13:59:00Z")) == (True, S)
    assert M.too_late(S, t("2026-12-10T14:20:00Z"))


def test_earnings_ai_checks_session_before_any_work():
    src = open(os.path.join(ROOT, "earnings_ai.py"), encoding="utf-8").read()
    i = src.index("market_session.too_late(_target")
    for later in ("STATE = load_state()", "universe = get_universe()", "find_filings(universe", "journal.to_csv"):
        assert i < src.index(later), later
    assert '_target = os.getenv("TARGET_SESSION", "")' in src
    assert 'if _target and market_session.too_late(' in src   # 회차 값이 없으면 예전 그대로


def test_earnings_ai_analysis_code_unchanged_except_guard():
    # 분석·평가 코드는 그대로: 이 수정이 earnings_ai.py 에 넣은 줄은 회차 확인 블록뿐
    r = subprocess.run(["git", "diff", "--no-color", "-U0", "62d8721", "--", "earnings_ai.py"], cwd=ROOT,
                       capture_output=True, text=True)
    if r.returncode != 0:      # 얕은 복제 등 기준 커밋이 없으면 생략
        return
    added = [ln[1:] for ln in r.stdout.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    removed = [ln for ln in r.stdout.splitlines() if ln.startswith("-") and not ln.startswith("---")]
    assert removed == []
    allowed = ("", "#", "import market_session", "_target", "if _target", "    print(f\"회차", "    market_session.mark",
               "    raise SystemExit(0)")
    assert all(a.strip() == "" or a.startswith(allowed) for a in added), added


# ───────── GitHub 조회 (가짜 응답) ─────────
def fake_runs(runs, jobs):
    calls = []

    def _gh(path):
        calls.append(path)
        if "/jobs" in path:
            rid = int(re.search(r"runs/(\d+)/jobs", path).group(1))
            return {"jobs": jobs.get(rid, [GATE])}
        page = int(re.search(r"[?&]page=(\d+)", path).group(1))
        return {"workflow_runs": runs if page == 1 else []}
    return _gh, calls


def run(i, created, status="completed", event="workflow_dispatch"):
    return {"id": i, "created_at": created, "status": status, "event": event}


START = t("2026-12-10T11:00:00Z")   # 06:00 EST


def test_collect_oldest_first_and_stops_at_done(monkeypatch):
    runs = [run(3, "2026-12-10T12:50:00Z"), run(1, "2026-12-10T12:37:14Z"),
            run(2, "2026-12-10T12:40:00Z", event="schedule"), run(9, "2026-12-10T13:00:00Z"),
            run(4, "2026-12-10T12:55:00Z", "queued")]
    jobs = {1: [GATE, job(S, conclusion="failure")], 2: [GATE, job(S, steps=ON_TIME)]}
    _gh, calls = fake_runs(runs, jobs)
    monkeypatch.setattr(G, "_gh", _gh)
    assert G.collect("o/r", WF, JOB, S, START, self_id=9) == ["FAILED", "SUCCESS"]
    assert not any("runs/3/jobs" in c or "runs/9/jobs" in c or "runs/4/jobs" in c for c in calls)
    assert "created=%3E%3D2026-12-09T23:00:00Z" in calls[0]   # 창 시작 12시간 전부터


def test_collect_in_progress_gate_counts_as_running(monkeypatch):
    _gh, _ = fake_runs([run(5, "2026-12-10T12:37:14Z", "in_progress")], {5: [GATE]})
    monkeypatch.setattr(G, "_gh", _gh)
    assert G.collect("o/r", WF, JOB, S, START, self_id="") == ["RUNNING"]


def test_late_runs_of_previous_session_are_not_counted(monkeypatch):
    # 12-08 같은 경우: 전날 회차 예약이 밤에 늦게 떠 창 밖이라 건너뜀 → 오늘 회차 처리로 세지 않음
    runs = [run(1, "2026-12-10T02:29:47Z", event="schedule"), run(2, "2026-12-09T23:43:42Z", event="schedule"),
            run(3, "2026-12-10T03:39:05Z")]
    jobs = {1: [GATE, job(None, conclusion="skipped")], 2: [GATE, job(None, conclusion="skipped")],
            3: [GATE, job("2026-12-09", steps=ON_TIME)]}
    _gh, _ = fake_runs(runs, jobs)
    monkeypatch.setattr(G, "_gh", _gh)
    assert G.collect("o/r", WF, JOB, S, START, self_id="") == []
    assert go("workflow_dispatch", "external", []) == (True, S)


def test_run_created_before_window_but_done_inside_counts(monkeypatch):
    _gh, _ = fake_runs([run(1, "2026-12-10T10:59:00Z")], {1: [GATE, job(S, steps=ON_TIME)]})
    monkeypatch.setattr(G, "_gh", _gh)
    assert G.collect("o/r", WF, JOB, S, START, self_id="") == ["SUCCESS"]


def test_incomplete_history_closes_gate(monkeypatch, tmp_path):
    many = [run(i, "2026-12-10T12:%02d:00Z" % (i % 60)) for i in range(100)]
    monkeypatch.setattr(G, "_gh", lambda p: {"workflow_runs": many} if "/runs?" in p else {"jobs": [GATE]})
    try:
        G.collect("o/r", WF, JOB, S, START, self_id="")
        raise AssertionError("쪽수 한도에서 멈춰야 함")
    except G.Incomplete:
        pass
    few = [run(i, "2026-12-10T12:40:00Z") for i in range(20)]
    monkeypatch.setattr(G, "MAX_LOOKUPS", 10)
    monkeypatch.setattr(G, "_gh", lambda p: {"workflow_runs": few} if "/runs?" in p and "&page=1&" in p
                        else ({"workflow_runs": []} if "/runs?" in p else {"jobs": [GATE]}))
    try:
        G.collect("o/r", WF, JOB, S, START, self_id="")
        raise AssertionError("조회 수 한도에서 멈춰야 함")
    except G.Incomplete:
        pass
    out = tmp_path / "out"
    for err in (G.Incomplete("x"), subprocess.CalledProcessError(1, "gh")):
        def boom(*a, e=err):
            raise e
        monkeypatch.setattr(G, "collect", boom)
        monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
        monkeypatch.setenv("GITHUB_OUTPUT", str(out))
        monkeypatch.setenv("GATE_NOW", f"{S}T{SCHED}:14Z")
        monkeypatch.setenv("EVENT", "schedule")
        monkeypatch.setenv("AUTORUN", "true")
        out.write_text("")
        G.main(["gate.py", "gate", WF, JOB])
        assert "go=false" in out.read_text()


# ───────── 워크플로 ─────────
def wf_text(name=WF):
    return open(os.path.join(ROOT, ".github", "workflows", name), encoding="utf-8").read()


def test_workflow_wires_session_markers():
    s = wf_text()
    assert "bash tools/external_gate.sh daily.yml run" in s
    assert "session: ${{ steps.g.outputs.session }}" in s
    assert "name: run ${{ needs.gate.outputs.session }}" in s
    for step in (G.DONE_STEP, G.LATE_STEP, G.NOT_READY_STEP):
        assert f"- name: {step}" in s, step
    assert "TARGET_SESSION: ${{ needs.gate.outputs.session }}" in s
    assert "id: ai" in s and "steps.ai.outputs.state" in s
    assert 'cron: "37 12 * * 1-5"' in s          # 예약 시각은 그대로
    assert "ONLY_LOGS: ${{ false }}" in s          # 결과 저장 방식은 그대로
    assert "bash tools/watchdog.sh daily.yml run" in wf_text("watchdog.yml")
    assert 'cron: "20 14 * * 1-5"' in wf_text("watchdog.yml")


def test_done_marker_needs_saved_results():
    s = wf_text()
    save, done = s.index("- name: 결과·실행 기록 저장"), s.index(f"- name: {G.DONE_STEP}")
    assert save < done
    blk = s[done:s.index("- name: 회차 시각 확인")]
    assert "always()" not in blk and "steps.ai.outputs.state != 'not_ready'" in blk


def test_late_marker_fails_closed():
    s = wf_text()
    blk = s[s.index(f"- name: {G.LATE_STEP}"):s.index(f"- name: {G.NOT_READY_STEP}")]
    assert "steps.late.outputs.late != 'false'" in blk   # 시각 확인 값이 없으면 늦은 쪽으로


def test_cli_window_and_opened():
    r = subprocess.run([sys.executable, os.path.join(ROOT, "market_session.py"), "window", "--now",
                        "2026-12-08T12:37:15Z"], capture_output=True, text=True)
    assert r.stdout.strip() == "2026-12-08"
    r = subprocess.run([sys.executable, os.path.join(ROOT, "market_session.py"), "window", "--now",
                        "2026-12-08T02:29:47Z"], capture_output=True, text=True)
    assert r.stdout.strip() == ""
    r = subprocess.run([sys.executable, os.path.join(ROOT, "market_session.py"), "opened", S, "--now",
                        "2026-12-10T14:31:00Z"], capture_output=True, text=True)
    assert r.stdout.strip() == "true"


# ───────── 점검(watchdog) ─────────
def _watchdog(tmp_path, now, runs, jobs, fail=False):
    """가짜 gh 로 watchdog.sh 를 돌린다. 반환: (종료 코드, 출력, 다시 걸기 호출 수)"""
    fixture = tmp_path / "fx.json"
    fixture.write_text(json.dumps({"runs": runs, "jobs": {str(k): v for k, v in jobs.items()}}))
    log = tmp_path / "posts"
    gh = tmp_path / "gh"
    if fail:
        gh.write_text("#!/bin/sh\necho 'api error' >&2\nexit 1\n")
    else:
        gh.write_text(f"""#!{sys.executable}
import json, re, sys
fx = json.load(open({str(fixture)!r}))
a = sys.argv[1:]
if "-X" in a:
    open({str(log)!r}, "a").write(" ".join(a) + "\\n"); sys.exit(0)
p = a[-1]
m = re.search(r"runs/(\\d+)/jobs", p)
if m:
    print(json.dumps({{"jobs": fx["jobs"].get(m.group(1), [])}}))
else:
    print(json.dumps({{"workflow_runs": fx["runs"] if "&page=1&" in p else []}}))
""")
    gh.chmod(gh.stat().st_mode | stat.S_IEXEC)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "GITHUB_REPOSITORY": "o/earnings-ai-engine",
           "WATCHDOG_NOW": now}
    for k in ("TG_TOKEN", "TG_CHAT", "TG_TRADING_TOKEN", "TG_TRADING_CHAT"):
        env.pop(k, None)
    r = subprocess.run(["bash", os.path.join(ROOT, "tools", "watchdog.sh"), WF, JOB], env=env,
                       capture_output=True, text=True)
    posts = log.read_text().count("dispatches") if log.exists() else 0
    return r.returncode, r.stdout, posts


WD = "2026-12-10T14:20:00Z"   # watchdog 예약 시각 (창은 이미 닫힘 → 다시 걸지 않고 알림만)


def test_watchdog_success_does_nothing(tmp_path):
    rc, out, posts = _watchdog(tmp_path, WD, [run(1, "2026-12-10T12:37:14Z")],
                               {1: [GATE, job(S, steps=ON_TIME)]})
    assert rc == 0 and "state=SUCCESS" in out and "session=2026-12-10" in out and "정상" in out and posts == 0


def test_watchdog_not_run_after_window_does_not_backfill(tmp_path):
    rc, out, posts = _watchdog(tmp_path, WD, [], {})
    assert "state=NOT_RUN" in out and "window=closed" in out and posts == 0


def test_watchdog_skipped_is_not_done(tmp_path):
    rc, out, posts = _watchdog(tmp_path, WD, [run(1, "2026-12-10T12:37:14Z")], {1: [GATE, job(None, conclusion="skipped")]})
    assert "state=SKIPPED" in out and posts == 0


def test_watchdog_in_window_reruns_once(tmp_path):
    rc, out, posts = _watchdog(tmp_path, "2026-12-10T13:00:00Z", [run(1, "2026-12-10T12:37:14Z")],
                               {1: [GATE, job(None, conclusion="skipped")]})
    assert "state=SKIPPED" in out and "window=open" in out and posts == 1


def test_watchdog_late_and_failed_notify_without_rerun(tmp_path):
    rc, out, posts = _watchdog(tmp_path, WD, [run(1, "2026-12-10T12:37:14Z")],
                               {1: [GATE, job(S, steps=[(G.DONE_STEP, "success"), (G.LATE_STEP, "success")])]})
    assert "state=LATE" in out and posts == 0
    rc, out, posts = _watchdog(tmp_path, WD, [run(1, "2026-12-10T12:37:14Z")], {1: [GATE, job(S, conclusion="failure")]})
    assert "state=FAILED" in out and posts == 0


def test_watchdog_before_window_checks_previous_session(tmp_path):
    rc, out, posts = _watchdog(tmp_path, "2026-12-10T05:00:00Z", [], {})   # 00:00 EST: 오늘 창 전 → 전 거래일
    assert "session=2026-12-09" in out and posts == 0


def test_watchdog_unknown_when_history_lookup_fails(tmp_path):
    rc, out, posts = _watchdog(tmp_path, WD, [], {}, fail=True)
    assert "state=UNKNOWN" in out and posts == 0


# ───────── 독립 검토 보강 (12-10) ─────────
def test_done_then_time_check_cancelled_or_missing_is_not_success():
    # 완료 표시 뒤 시각 확인이 취소·누락·실패하면 SUCCESS 로 보지 않는다 (늦은 쪽·부분 실패로 닫힘)
    cancelled = job(S, conclusion="cancelled", steps=[(G.DONE_STEP, "success"), (G.TIME_STEP, "cancelled"),
                                                      (G.LATE_STEP, "cancelled")])
    assert G.classify([GATE, cancelled], JOB, S) == "LATE"
    missing = job(S, conclusion="cancelled", steps=[(G.DONE_STEP, "success")])
    assert G.classify([GATE, missing], JOB, S) == "LATE"
    failed = job(S, conclusion="failure", steps=[(G.DONE_STEP, "success"), (G.TIME_STEP, "failure"),
                                                 (G.LATE_STEP, "skipped")])
    assert G.classify([GATE, failed], JOB, S) == "PARTIAL"
    no_late_skip = job(S, steps=[(G.DONE_STEP, "success"), (G.TIME_STEP, "success")])
    assert G.classify([GATE, no_late_skip], JOB, S) == "LATE"
    # 어느 쪽이든 회차는 처리된 것으로 보아 같은 회차를 다시 돌리지 않음 (중복 채점·비용 방지)
    for st in ("LATE", "PARTIAL"):
        assert go("schedule", "", [st]) == (False, S)


def test_workflow_step_names_match_gate_constants():
    s = wf_text()
    assert f"- name: {G.TIME_STEP}" in s
    order = [s.index(f"- name: {n}") for n in (G.DONE_STEP, G.TIME_STEP, G.LATE_STEP, G.NOT_READY_STEP)]
    assert order == sorted(order)


def test_watchdog_rerun_goes_through_autorun_check(tmp_path):
    # watchdog 이 다시 거는 실행은 via=external 로 걸려 게이트가 AUTORUN 을 확인한다 (수동 실행으로 우회 X)
    rc, out, posts = _watchdog(tmp_path, "2026-12-10T13:00:00Z", [run(1, "2026-12-10T12:37:14Z")],
                               {1: [GATE, job(None, conclusion="skipped")]})
    assert posts == 1
    assert "inputs[via]=external" in (tmp_path / "posts").read_text()
    assert go("workflow_dispatch", "external", [], autorun="false") == (False, "")


def test_concurrency_and_save_boundary_unchanged():
    s = wf_text()
    assert "concurrency:\n  group: earnings-ai-repo\n  cancel-in-progress: false" in s   # midcap 과 같은 묶음, 대기 실행 직렬
    assert "concurrency:\n  group: earnings-ai-repo\n  cancel-in-progress: false" in wf_text("midcap.yml")
    save = s[s.index("- name: 결과·실행 기록 저장"):s.index(f"- name: {G.DONE_STEP}")]
    assert "if: always()" in save and "ONLY_LOGS: ${{ false }}" in save
    assert 'bash .engine/tools/save.sh "daily run" data reports' in save
