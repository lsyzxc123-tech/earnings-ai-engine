"""공개 저장소에서 도는 기본 검사 — 예시 값(core.sample)만 쓴다. 비밀·실제 값 없이 돈다."""
import importlib
import os
import py_compile
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))


def py_files():
    for root, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__")]
        for f in files:
            if f.endswith(".py"):
                yield os.path.join(root, f)


def test_all_files_compile():
    for p in py_files():
        py_compile.compile(p, doraise=True)


def test_sample_core_has_every_value_the_code_reads():
    import check_core
    assert check_core.missing(os.path.join(ROOT, "core.sample")) == []


def test_refuses_to_run_without_core_dir():
    env = {k: v for k, v in os.environ.items() if k not in ("CORE_DIR", "CORE_SAMPLE")}
    r = subprocess.run([sys.executable, "-c", "import corecfg"], cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "CORE_DIR" in (r.stderr + r.stdout)


def test_sample_core_loads():
    env = dict(os.environ, CORE_SAMPLE="1")
    env.pop("CORE_DIR", None)
    r = subprocess.run([sys.executable, "-c", "import corecfg; print(len(corecfg._PARAMS))"], cwd=ROOT, env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_workflows_follow_the_rules():
    """워크플로: action 은 커밋 해시로 고정, 기본 권한은 읽기, 실행 단계 출력은 공개 화면에 찍지 않음"""
    wf = os.path.join(ROOT, ".github", "workflows")
    for f in sorted(os.listdir(wf)):
        s = open(os.path.join(wf, f), encoding="utf-8").read()
        for line in s.splitlines():
            if "uses:" in line:
                ref = line.split("@", 1)[1].split()[0]
                assert len(ref) == 40 and all(c in "0123456789abcdef" for c in ref), f"{f}: {line.strip()}"
        assert "pull_request_target" not in s, f
        assert "permissions:\n  contents: read\n" in s, f
        if f == "ci.yml":
            assert "secrets." not in s, f
        elif f == "watchdog.yml":   # 점검만: 비공개 저장소를 안 읽고, 텔레그램 비밀값만 쓴다
            assert set(re.findall(r"secrets\.(\w+)", s)) <= {"TELEGRAM_BOT_TOKEN", "TELEGRAM_OWNER_CHAT_ID", "TELEGRAM_TRADING_BOT_TOKEN", "TELEGRAM_TRADING_CHAT_ID"}, f
            assert "CORE_REPO_TOKEN" not in s and "persist-credentials: false" in s, f
        else:
            assert "shell: bash .engine/tools/quiet.sh {0}" in s, f
            assert "secrets.CORE_REPO_TOKEN" in s, f


RETIRED_WORKFLOWS = {"reaction.yml"}   # 쓰지 않아 지운 워크플로 (12-11, PR #13). 다른 PR 이 고치다 되살리지 않게


def test_retired_workflows_stay_removed():
    """지운 워크플로가 브랜치 병합·충돌 해결로 다시 생기면 실패한다 (#13 삭제 vs #15 수정 충돌, GPT 12-11 재검토 6번)."""
    wf = os.path.join(ROOT, ".github", "workflows")
    back = RETIRED_WORKFLOWS & set(os.listdir(wf))
    assert not back, f"지운 워크플로가 다시 생김: {sorted(back)} — 되살리려면 이 목록에서 빼는 PR 과 승인 먼저"
def test_workflows_that_save_to_the_core_repo_share_one_queue():
    """비공개 저장소에 결과를 저장(save.sh)하는 워크플로는 concurrency group 이 하나여야 한다.
    save.sh 는 `git pull --rebase -X theirs` 라, 따로 도는 두 실행이 같은 파일(data/state.json 등)을 고치면
    뒤에 저장한 쪽이 앞선 저장의 겹치는 줄을 말없이 덮는다 (2026-12-11 합성 재현: 누적 비용·변경 기록 한 줄씩 사라짐)."""
    wf = os.path.join(ROOT, ".github", "workflows")
    groups = {}
    for f in sorted(os.listdir(wf)):
        s = open(os.path.join(wf, f), encoding="utf-8").read()
        if "tools/save.sh" not in s:
            continue
        m = re.search(r"^concurrency:\n  group: ([\w.-]+)", s, re.M)
        assert m, f"{f}: concurrency group 없음"
        groups[f] = m.group(1)
    assert len(set(groups.values())) == 1, groups
