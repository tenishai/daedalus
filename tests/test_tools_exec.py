"""exec.run through LocalWorkspace: real processes, no stubs (tenishai/agents#51)."""

import os
import sys
import time

import pytest

from daedalus.bundle import Bundle, BundleError
from daedalus.tools.exec import ExecToolProvider

PY = sys.executable


@pytest.fixture
def root(tmp_path):
    (tmp_path / "sub").mkdir()
    return tmp_path


async def run(provider, **payload):
    return await provider.call("exec.run", payload)


async def test_runs_a_command_and_reports_exit_and_output(root):
    out = await run(ExecToolProvider([str(root)]), command=[PY, "-c", "print('hi')"])
    assert out.startswith("exit 0 (")
    assert "--- stdout ---\nhi\n" in out


async def test_a_failing_command_reports_its_code_and_stderr(root):
    out = await run(
        ExecToolProvider([str(root)]),
        command=[PY, "-c", "import sys; sys.stderr.write('bad'); sys.exit(3)"],
    )
    assert out.startswith("exit 3 (")
    assert "--- stderr ---\nbad" in out


async def test_runs_in_the_first_root_by_default_and_in_a_cwd_under_it(root):
    provider = ExecToolProvider([str(root)])
    here = [PY, "-c", "import os; print(os.getcwd())"]
    assert str(root.resolve()) in await run(provider, command=here)
    assert str((root / "sub").resolve()) in await run(provider, command=here, cwd=str(root / "sub"))


@pytest.mark.parametrize("command", [[], ["echo", 3], None, 5])
async def test_the_command_must_be_a_non_empty_argv_list(root, command):
    with pytest.raises(ValueError, match="non-empty list of strings"):
        await run(ExecToolProvider([str(root)]), command=command)


@pytest.mark.parametrize(
    ("command", "hint"),
    [
        ("python -m pytest -q tests", '["python", "-m", "pytest", "-q", "tests"]'),
        ('echo "two words"', '["echo", "two words"]'),
        ('["python", "-m", "pytest"]', 'send the list itself: ["python", "-m", "pytest"]'),
        ("cat a.txt | wc -l", "shell syntax (|)"),
        ("ls > out.txt", "shell syntax (>)"),
        ("ls *.py", "shell syntax (*)"),
        ("echo $HOME", "shell syntax ($)"),
        ('echo "unterminated', "could not be split into arguments"),
        ("   ", "got an empty one"),
        ("git status\ngit push --force", "a line break"),
        ("pytest\r\nls", "a line break"),
        ("FOO=bar python x.py", "a variable assignment"),
    ],
)
async def test_a_shell_string_is_still_refused_but_the_error_shows_the_argv(root, command, hint):
    with pytest.raises(ValueError, match="non-empty list of strings") as caught:
        await run(ExecToolProvider([str(root)]), command=command)
    assert hint in str(caught.value)


async def test_a_string_is_never_run_even_when_it_splits_cleanly(root):
    # Option 2 of the issue (accept a JSON-encoded list) was not taken: a string stays refused.
    marker = root / "ran"
    with pytest.raises(ValueError):
        await run(ExecToolProvider([str(root)]), command=f"touch {marker}")
    with pytest.raises(ValueError):
        await run(ExecToolProvider([str(root)]), command=f'["touch", "{marker}"]')
    assert not marker.exists()


async def test_a_cwd_outside_the_roots_is_refused(root, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside")
    (root / "escape").symlink_to(outside)
    provider = ExecToolProvider([str(root)])
    for cwd in (str(outside), str(root / "escape"), str(root / ".." )):
        with pytest.raises(PermissionError, match="outside the allowed roots"):
            await run(provider, command=[PY, "-c", "pass"], cwd=cwd)


async def test_the_commands_allowlist_is_enforced(root):
    provider = ExecToolProvider([str(root)], commands=["echo"])
    assert "--- stdout ---\nok\n" in await run(provider, command=["echo", "ok"])
    with pytest.raises(PermissionError, match="not an allowed program"):
        await run(provider, command=[PY, "-c", "pass"])


@pytest.mark.parametrize("bad", ["/bin/echo", "./echo", ""])
def test_the_allowlist_takes_bare_names_only(root, bad):
    with pytest.raises(ValueError, match="bare program names"):
        ExecToolProvider([str(root)], commands=[bad])


async def test_the_agents_environment_is_not_passed_to_the_command(root, monkeypatch):
    monkeypatch.setenv("AGENT_SECRET", "s3cret")
    monkeypatch.setenv("PASSED_ON", "yes")
    provider = ExecToolProvider([str(root)], env=["PASSED_ON"])
    out = await run(provider, command=[PY, "-c", "import os; print(sorted(os.environ))"])
    assert "AGENT_SECRET" not in out
    assert "PASSED_ON" in out and "PATH" in out


async def test_a_timeout_kills_the_whole_process_group(root):
    provider = ExecToolProvider([str(root)], timeout=30)
    # The child starts a grandchild, prints its pid, then both sleep.
    script = (
        "import subprocess, sys, time; "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        "print(p.pid, flush=True); time.sleep(60)"
    )
    started = time.monotonic()
    out = await run(provider, command=[PY, "-c", script], timeout=1)
    assert time.monotonic() - started < 15
    assert out.startswith("timed out after 1s; the process group was killed")
    grandchild = int(out.split("--- stdout ---\n")[1].split()[0])
    for _ in range(50):
        try:
            os.kill(grandchild, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        pytest.fail("the grandchild outlived the timeout")


async def test_a_requested_timeout_is_capped_at_the_configured_one(root):
    provider = ExecToolProvider([str(root)], timeout=1)
    out = await run(provider, command=[PY, "-c", "import time; time.sleep(30)"], timeout=600)
    assert out.startswith("timed out after 1s")


async def test_long_output_keeps_its_start_and_its_end(root):
    provider = ExecToolProvider([str(root)], max_output=1000)
    script = "print('START' + 'x' * 100000 + 'END')"
    out = await run(provider, command=[PY, "-c", script])
    stdout = out.split("--- stdout ---\n")[1]
    assert stdout.startswith("START") and "END" in stdout
    assert "bytes elided" in stdout and len(stdout) < 2000


async def test_an_unknown_program_is_a_plain_error(root):
    with pytest.raises(ValueError, match="program not found"):
        await run(ExecToolProvider([str(root)]), command=["no-such-program-xyz"])


@pytest.mark.parametrize("config", [{"timeout": "0"}, {"max_output": "lots"}, {"backend": "e2b"}])
def test_bad_config_is_refused_at_load(root, config):
    with pytest.raises(ValueError):
        ExecToolProvider([str(root)], **config)


def _bundle(tmp_path, ceiling: str):
    (tmp_path / "agent-card.json").write_text("{}")
    (tmp_path / "persona.md").write_text("You are x.\n")
    (tmp_path / "agent.yaml").write_text(
        "name: x\nmodel:\n  id: m\n"
        "tools:\n  builtin:\n    exec:\n      roots: ['.']\n      timeout: '${EXEC_TIMEOUT:-60}'\n"
        "  allow: ['exec.run']\n"
        f"approvals:\n  ceiling:\n{ceiling}"
    )
    return Bundle.load(tmp_path)


def test_exec_without_the_ceiling_consent_is_a_bundle_error(tmp_path):
    from daedalus.agent import Agent

    with pytest.raises(BundleError, match="approvals.ceiling.exec: true"):
        Agent(_bundle(tmp_path, "    write: false\n"))


async def test_exec_with_the_ceiling_consent_is_offered(tmp_path):
    from daedalus.agent import Agent

    agent = Agent(_bundle(tmp_path, "    exec: true\n"))
    try:
        assert "exec.run" in {t["name"] for t in await agent.tools.tools()}
    finally:
        await agent.aclose()


async def test_an_exit_is_seen_even_while_a_background_child_holds_stdout(root):
    # Prudence on #121: wait() also waits for the pipes, so this used to report a
    # timeout after the full timeout and lose the exit code.
    provider = ExecToolProvider([str(root)], timeout=10)
    started = time.monotonic()
    out = await run(provider, command=["sh", "-c", "sleep 30 & echo hi; exit 7"])
    assert out.startswith("exit 7 ("), out[:80]
    assert "--- stdout ---\nhi" in out
    assert time.monotonic() - started < 6


async def test_cancelling_the_call_kills_the_command(root):
    import asyncio

    marker = root / "marker"
    provider = ExecToolProvider([str(root)], timeout=30)
    script = f"import time, pathlib; time.sleep(2); pathlib.Path({str(marker)!r}).write_text('x')"
    task = asyncio.create_task(run(provider, command=[PY, "-c", script]))
    await asyncio.sleep(0.5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(3)
    assert not marker.exists(), "the command outlived its cancelled call"


async def test_a_relative_cwd_is_relative_to_the_first_root(root, monkeypatch):
    monkeypatch.chdir("/")
    here = [PY, "-c", "import os; print(os.getcwd())"]
    out = await run(ExecToolProvider([str(root)]), command=here, cwd="sub")
    assert str((root / "sub").resolve()) in out
