from __future__ import annotations

import sys
from argparse import ArgumentTypeError
from signal import SIGINT
from subprocess import PIPE, Popen
from time import sleep
from typing import TYPE_CHECKING
from unittest import mock

import pytest

from tox.session.cmd.run import parallel
from tox.session.cmd.run.parallel import (
    calculate_has_spinner,
    calculate_max_workers_run_parallel,
    legacy_should_use_parallel,
    parse_num_processes,
    validate_no_capture_for_parallel,
)
from tox.tox_env.api import ToxEnv
from tox.tox_env.errors import Fail
from tox.util.cpu import auto_detect_cpus

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture

    from tox.pytest import MonkeyPatch, ToxProjectCreator


def test_parse_num_processes_all() -> None:
    assert parse_num_processes("all") is None


def test_parse_num_processes_auto() -> None:
    auto = parse_num_processes("auto")
    assert isinstance(auto, int)
    assert auto > 0


def test_parse_num_processes_exact() -> None:
    assert parse_num_processes("3") == 3


def test_parse_num_processes_not_number() -> None:
    with pytest.raises(ArgumentTypeError, match="value must be a positive number"):
        parse_num_processes("3df")


def test_parse_num_processes_minus_one() -> None:
    with pytest.raises(ArgumentTypeError, match="value must be positive"):
        parse_num_processes("-1")


def test_calculate_max_workers_run_parallel_zero_becomes_auto() -> None:
    """In run-parallel entry, parallel=0 means auto-detect CPUs."""
    expected = auto_detect_cpus()
    assert calculate_max_workers_run_parallel(0) == expected


def test_calculate_max_workers_run_parallel_positive_passthrough() -> None:
    """Positive numbers pass through unchanged."""
    assert calculate_max_workers_run_parallel(4) == 4
    assert calculate_max_workers_run_parallel(1) == 1


def test_calculate_max_workers_run_parallel_none_is_unlimited() -> None:
    """None (from "all") means unlimited workers."""
    assert calculate_max_workers_run_parallel(None) is None


def test_calculate_has_spinner_default_enabled() -> None:
    """Spinner is enabled by default."""
    assert calculate_has_spinner(parallel_no_spinner=False, parallel_live=False) is True


def test_calculate_has_spinner_disabled_by_no_spinner() -> None:
    """--parallel-no-spinner disables spinner."""
    assert calculate_has_spinner(parallel_no_spinner=True, parallel_live=False) is False


def test_calculate_has_spinner_disabled_by_live() -> None:
    """--parallel-live disables spinner (live output and spinner don't mix)."""
    assert calculate_has_spinner(parallel_no_spinner=False, parallel_live=True) is False


def test_calculate_has_spinner_both_flags_disabled() -> None:
    """Both flags set: spinner is disabled."""
    assert calculate_has_spinner(parallel_no_spinner=True, parallel_live=True) is False


def test_legacy_should_use_parallel_zero_is_false() -> None:
    """In legacy entry, parallel=0 means sequential."""
    from argparse import Namespace

    options = Namespace(parallel=0)
    assert legacy_should_use_parallel(options) is False


def test_legacy_should_use_parallel_none_is_true() -> None:
    """In legacy entry, parallel=None ("all") means parallel."""
    from argparse import Namespace

    options = Namespace(parallel=None)
    assert legacy_should_use_parallel(options) is True


def test_legacy_should_use_parallel_positive_is_true() -> None:
    """In legacy entry, parallel=N (N>0) means parallel."""
    from argparse import Namespace

    options = Namespace(parallel=4)
    assert legacy_should_use_parallel(options) is True


def test_validate_no_capture_for_parallel_no_capture_raises() -> None:
    """--no-capture with parallel raises SystemExit."""
    from argparse import Namespace

    options = Namespace(no_capture=True)
    with pytest.raises(SystemExit, match="--no-capture cannot be used with parallel mode"):
        validate_no_capture_for_parallel(options)


def test_validate_no_capture_for_parallel_no_capture_false_passes() -> None:
    """no_capture=False passes validation."""
    from argparse import Namespace

    options = Namespace(no_capture=False)
    validate_no_capture_for_parallel(options)


def test_parallel_general(tox_project: ToxProjectCreator, monkeypatch: MonkeyPatch, mocker: MockerFixture) -> None:
    def setup(self: ToxEnv) -> None:
        if self.name == "f":
            msg = "something bad happened"
            raise Fail(msg)
        return prev_setup(self)

    prev_setup = ToxEnv._setup_env  # noqa: SLF001
    mocker.patch.object(ToxEnv, "_setup_env", autospec=True, side_effect=setup)
    monkeypatch.setenv("PATH", "")

    ini = """
    [tox]
    no_package=true
    skip_missing_interpreters = true
    env_list= a, b, c, d, e, f
    [testenv]
    commands=python -c 'print("run {env_name}")'
    depends = !c: c
    parallel_show_output = c: true
    [testenv:d]
    base_python = missing_skip
    [testenv:e]
    commands=python -c 'import sys; print("run {env_name}"); sys.exit(1)'
    """
    project = tox_project({"tox.ini": ini})
    outcome = project.run("p", "-p", "all")
    outcome.assert_failed()

    out = outcome.out
    oks, skips, fails = {"a", "b", "c"}, {"d"}, {"e", "f"}
    missing = set()
    for env in "a", "b", "c", "d", "e", "f":
        if env in {"c", "e"}:
            assert "run c" in out, out
        elif env == "f":
            assert "f: failed with something bad happened" in out, out
        else:
            assert f"run {env}" not in out, out
        of_type = "OK" if env in oks else ("SKIP" if env in skips else "FAIL")
        of_type_icon = "✔" if env in oks else ("⚠" if env in skips else "✖")
        env_done = f"{env}: {of_type} {of_type_icon}"
        is_missing = env_done not in out
        if is_missing:
            missing.add(env_done)
        env_report = f"  {env}: {of_type} {'code 1 ' if env in fails else ''}("
        assert env_report in out, out
        if not is_missing:
            assert out.index(env_done) < out.index(env_report), out
    assert len(missing) == 1, out


def test_parallel_run_live_out(tox_project: ToxProjectCreator) -> None:
    ini = """
    [tox]
    no_package=true
    env_list= a, b
    [testenv]
    commands=python -c 'print("run {env_name}")'
    """
    project = tox_project({"tox.ini": ini})
    outcome = project.run("p", "-p", "2", "--parallel-live")
    outcome.assert_success()
    assert "python -c" in outcome.out
    assert "run a" in outcome.out
    assert "run b" in outcome.out


def test_parallel_show_output_with_pkg(tox_project: ToxProjectCreator, demo_pkg_inline: Path) -> None:
    ini = "[testenv]\nparallel_show_output=True\ncommands=python -c 'print(\"r {env_name}\")'"
    project = tox_project({"tox.ini": ini})
    result = project.run("p", "--root", str(demo_pkg_inline), "--workdir", str(project.path / ".tox"))
    result.assert_success()
    assert "r py" in result.out


@pytest.mark.skipif(sys.platform == "win32", reason="You need a conhost shell for keyboard interrupt")
@pytest.mark.flaky(max_runs=3, min_passes=1)
def test_keyboard_interrupt(tox_project: ToxProjectCreator, demo_pkg_inline: Path, tmp_path: Path) -> None:
    marker = tmp_path / "a"
    ini = f"""
    [testenv]
    package=wheel
    commands=python -c 'from time import sleep; from pathlib import Path; \
                        p = Path("{marker!s}"); p.write_text(""); sleep(100)'
    [testenv:dep]
    depends=py
    """
    proj = tox_project(
        {
            "tox.ini": ini,
            "pyproject.toml": (demo_pkg_inline / "pyproject.toml").read_text(),
            "build.py": (demo_pkg_inline / "build.py").read_text(),
        },
    )
    cmd = ["-c", str(proj.path / "tox.ini"), "p", "-p", "1", "-e", f"py,py{sys.version_info[0]},dep"]
    process = Popen([sys.executable, "-m", "tox", *cmd], stdout=PIPE, stderr=PIPE, universal_newlines=True)
    while not marker.exists() and (process.poll() is None):
        sleep(0.05)
    process.send_signal(SIGINT)
    out, err = process.communicate()
    assert process.returncode != 0
    assert "KeyboardInterrupt" in err, err
    assert "KeyboardInterrupt - teardown started\n" in out, out
    assert "interrupt tox environment: py\n" in out, out
    assert "requested interrupt of" in out, out
    assert "send signal SIGINT" in out, out
    assert "interrupt finished with success" in out, out
    assert "interrupt tox environment: .pkg" in out, out
    assert "BrokenPipeError" not in out, out
    assert "BrokenPipeError" not in err, err
    assert "KeyError" not in out, out
    assert "KeyError" not in err, err


def test_parallels_help(tox_project: ToxProjectCreator) -> None:
    outcome = tox_project({"tox.ini": ""}).run("p", "-h")
    outcome.assert_success()


def test_parallel_legacy_accepts_no_arg(tox_project: ToxProjectCreator) -> None:
    outcome = tox_project({"tox.ini": ""}).run("-p", "-h")
    outcome.assert_success()


def test_parallel_requires_arg(tox_project: ToxProjectCreator) -> None:
    outcome = tox_project({"tox.ini": ""}).run("p", "-p", "-h")
    outcome.assert_failed()
    assert "argument -p/--parallel: expected one argument" in outcome.err


def test_parallel_no_spinner(tox_project: ToxProjectCreator) -> None:
    """Ensure passing `--parallel-no-spinner` implies `--parallel`."""
    with mock.patch.object(parallel, "execute") as mocked:
        tox_project({"tox.ini": ""}).run("p", "--parallel-no-spinner")

    mocked.assert_called_once_with(
        mock.ANY,
        max_workers=auto_detect_cpus(),
        has_spinner=False,
        live=False,
    )


def test_parallel_no_spinner_with_parallel(tox_project: ToxProjectCreator) -> None:
    """Ensure `--parallel N` is still respected with `--parallel-no-spinner`."""
    with mock.patch.object(parallel, "execute") as mocked:
        tox_project({"tox.ini": ""}).run("p", "--parallel-no-spinner", "--parallel", "2")

    mocked.assert_called_once_with(
        mock.ANY,
        max_workers=2,
        has_spinner=False,
        live=False,
    )


def test_parallel_no_spinner_ci(
    tox_project: ToxProjectCreator, mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ensure spinner is disabled by default in CI."""
    mocked = mocker.patch.object(parallel, "execute")
    monkeypatch.setenv("CI", "1")

    tox_project({"tox.ini": ""}).run("p")

    mocked.assert_called_once_with(
        mock.ANY,
        max_workers=auto_detect_cpus(),
        has_spinner=False,
        live=False,
    )


def test_parallel_no_spinner_legacy_sequential(tox_project: ToxProjectCreator, mocker: MockerFixture) -> None:
    """--parallel-no-spinner alone should not force parallel mode in legacy command."""
    mocked = mocker.patch("tox.session.cmd.legacy.run_sequential")

    tox_project({"tox.ini": ""}).run("--parallel-no-spinner")

    mocked.assert_called_once()


def test_parallel_no_spinner_legacy_with_parallel(tox_project: ToxProjectCreator) -> None:
    """--parallel-no-spinner combined with -p should still run parallel without spinner."""
    with mock.patch.object(parallel, "execute") as mocked:
        tox_project({"tox.ini": ""}).run("--parallel-no-spinner", "-p", "all")

    mocked.assert_called_once_with(
        mock.ANY,
        max_workers=None,
        has_spinner=False,
        live=False,
    )


def test_parallel_list_dependencies(tox_project: ToxProjectCreator) -> None:
    proj = tox_project({
        "tox.toml": """
        [env_run_base]
        skip_install = true
        commands = [["python", "-c", "print('ok')"]]
        """
    })
    result = proj.run("p", "-e", "py", "--list-dependencies")
    result.assert_success()
    assert "pip==" in result.out


def test_no_capture_with_parallel_fails(tox_project: ToxProjectCreator) -> None:
    ini = "[testenv]\npackage=skip\ncommands=python --version"
    result = tox_project({"tox.ini": ini}).run("p", "-e", "py", "--no-capture")
    result.assert_failed()


def test_no_capture_short_flag_with_parallel_fails(tox_project: ToxProjectCreator) -> None:
    ini = "[testenv]\npackage=skip\ncommands=python --version"
    result = tox_project({"tox.ini": ini}).run("p", "-e", "py", "-i")
    result.assert_failed()


def test_run_parallel_p_zero_uses_auto(tox_project: ToxProjectCreator, mocker: MockerFixture) -> None:
    """In run-parallel entry, `-p 0` means auto-detect CPUs (parallel execution)."""
    mocked = mocker.patch.object(parallel, "execute")

    tox_project({"tox.ini": ""}).run("p", "-p", "0", "-e", "py")

    mocked.assert_called_once()
    max_workers = mocked.call_args[1]["max_workers"]
    assert max_workers == auto_detect_cpus()
    assert max_workers > 0


def test_legacy_p_zero_uses_sequential(tox_project: ToxProjectCreator, mocker: MockerFixture) -> None:
    """In legacy entry, `-p 0` means sequential execution (turn off parallel)."""
    run_sequential = mocker.patch("tox.session.cmd.legacy.run_sequential")
    run_parallel = mocker.patch("tox.session.cmd.legacy.run_parallel")

    tox_project({"tox.ini": ""}).run("le", "-p", "0", "-e", "py")

    assert run_sequential.call_count == 1
    assert run_parallel.call_count == 0


def test_run_parallel_default_is_auto(tox_project: ToxProjectCreator, mocker: MockerFixture) -> None:
    """run-parallel default is auto (parallel)."""
    mocked = mocker.patch.object(parallel, "execute")

    tox_project({"tox.ini": ""}).run("p", "-e", "py")

    mocked.assert_called_once()
    assert mocked.call_args[1]["max_workers"] == auto_detect_cpus()


def test_legacy_default_is_sequential(tox_project: ToxProjectCreator, mocker: MockerFixture) -> None:
    """legacy default is sequential (no parallel flag)."""
    run_sequential = mocker.patch("tox.session.cmd.legacy.run_sequential")
    run_parallel = mocker.patch("tox.session.cmd.legacy.run_parallel")

    tox_project({"tox.ini": ""}).run("le", "-e", "py")

    assert run_sequential.call_count == 1
    assert run_parallel.call_count == 0


def test_run_parallel_p_all_is_none(tox_project: ToxProjectCreator, mocker: MockerFixture) -> None:
    """`-p all` means unlimited workers (None)."""
    mocked = mocker.patch.object(parallel, "execute")

    tox_project({"tox.ini": ""}).run("p", "-p", "all", "-e", "py")

    mocked.assert_called_once()
    assert mocked.call_args[1]["max_workers"] is None


def test_run_parallel_p_auto_is_cpu_count(tox_project: ToxProjectCreator, mocker: MockerFixture) -> None:
    """`-p auto` means auto-detect CPUs."""
    mocked = mocker.patch.object(parallel, "execute")

    tox_project({"tox.ini": ""}).run("p", "-p", "auto", "-e", "py")

    mocked.assert_called_once()
    assert mocked.call_args[1]["max_workers"] == auto_detect_cpus()


def test_run_parallel_p_number_passthrough(tox_project: ToxProjectCreator, mocker: MockerFixture) -> None:
    """`-p N` passes through N as max_workers."""
    mocked = mocker.patch.object(parallel, "execute")

    tox_project({"tox.ini": ""}).run("p", "-p", "2", "-e", "py")

    mocked.assert_called_once()
    assert mocked.call_args[1]["max_workers"] == 2


def test_legacy_p_all_uses_parallel(tox_project: ToxProjectCreator, mocker: MockerFixture) -> None:
    """legacy `-p all` uses parallel execution."""
    run_sequential = mocker.patch("tox.session.cmd.legacy.run_sequential")
    run_parallel = mocker.patch("tox.session.cmd.legacy.run_parallel")

    tox_project({"tox.ini": ""}).run("le", "-p", "all", "-e", "py")

    assert run_sequential.call_count == 0
    assert run_parallel.call_count == 1


def test_legacy_p_auto_uses_parallel(tox_project: ToxProjectCreator, mocker: MockerFixture) -> None:
    """legacy `-p auto` uses parallel execution."""
    run_sequential = mocker.patch("tox.session.cmd.legacy.run_sequential")
    run_parallel = mocker.patch("tox.session.cmd.legacy.run_parallel")

    tox_project({"tox.ini": ""}).run("le", "-p", "auto", "-e", "py")

    assert run_sequential.call_count == 0
    assert run_parallel.call_count == 1


def test_legacy_p_number_uses_parallel(tox_project: ToxProjectCreator, mocker: MockerFixture) -> None:
    """legacy `-p N` (N>0) uses parallel execution."""
    run_sequential = mocker.patch("tox.session.cmd.legacy.run_sequential")
    run_parallel = mocker.patch("tox.session.cmd.legacy.run_parallel")

    tox_project({"tox.ini": ""}).run("le", "-p", "2", "-e", "py")

    assert run_sequential.call_count == 0
    assert run_parallel.call_count == 1


def test_run_parallel_default_spinner_enabled(tox_project: ToxProjectCreator, mocker: MockerFixture) -> None:
    """Default: spinner enabled, live disabled."""
    mocked = mocker.patch.object(parallel, "execute")

    tox_project({"tox.ini": ""}).run("p", "-e", "py")

    mocked.assert_called_once()
    assert mocked.call_args[1]["has_spinner"] is True
    assert mocked.call_args[1]["live"] is False


def test_run_parallel_live_enables_live_disables_spinner(
    tox_project: ToxProjectCreator, mocker: MockerFixture
) -> None:
    """`--parallel-live` enables live output and disables spinner."""
    mocked = mocker.patch.object(parallel, "execute")

    tox_project({"tox.ini": ""}).run("p", "-e", "py", "--parallel-live")

    mocked.assert_called_once()
    assert mocked.call_args[1]["has_spinner"] is False
    assert mocked.call_args[1]["live"] is True


def test_run_parallel_no_spinner_disables_spinner(
    tox_project: ToxProjectCreator, mocker: MockerFixture
) -> None:
    """`--parallel-no-spinner` disables spinner."""
    mocked = mocker.patch.object(parallel, "execute")

    tox_project({"tox.ini": ""}).run("p", "-e", "py", "--parallel-no-spinner")

    mocked.assert_called_once()
    assert mocked.call_args[1]["has_spinner"] is False
    assert mocked.call_args[1]["live"] is False


def test_run_parallel_both_flags_disable_spinner(tox_project: ToxProjectCreator, mocker: MockerFixture) -> None:
    """Both flags: spinner disabled, live enabled."""
    mocked = mocker.patch.object(parallel, "execute")

    tox_project({"tox.ini": ""}).run("p", "-e", "py", "--parallel-live", "--parallel-no-spinner")

    mocked.assert_called_once()
    assert mocked.call_args[1]["has_spinner"] is False
    assert mocked.call_args[1]["live"] is True


def test_legacy_parallel_live_flags(tox_project: ToxProjectCreator, mocker: MockerFixture) -> None:
    """legacy with -p and --parallel-live should pass flags to run_parallel."""
    mocked = mocker.patch.object(parallel, "execute")

    tox_project({"tox.ini": ""}).run("le", "-p", "2", "-e", "py", "--parallel-live")

    mocked.assert_called_once()
    assert mocked.call_args[1]["has_spinner"] is False
    assert mocked.call_args[1]["live"] is True


def test_legacy_no_capture_with_parallel_fails(tox_project: ToxProjectCreator) -> None:
    """legacy `-p N` with `--no-capture` should fail."""
    ini = "[testenv]\npackage=skip\ncommands=python --version"
    result = tox_project({"tox.ini": ini}).run("le", "-p", "2", "-e", "py", "--no-capture")
    result.assert_failed()
    assert "--no-capture cannot be used with parallel mode" in str(result.code)


def test_legacy_no_capture_without_parallel_works(tox_project: ToxProjectCreator) -> None:
    """legacy without `-p` and with `--no-capture` should work (sequential)."""
    ini = "[testenv]\npackage=skip\ncommands=python -c 'print(\"hello\")'"
    project = tox_project({"tox.ini": ini})
    execute_calls = project.patch_execute(lambda _r: 0)
    result = project.run("le", "-e", "py", "--no-capture")
    result.assert_success()
    assert execute_calls.call_count > 0


def test_legacy_p_all_no_capture_fails(tox_project: ToxProjectCreator) -> None:
    """legacy `-p all` with `--no-capture` should fail."""
    ini = "[testenv]\npackage=skip\ncommands=python --version"
    result = tox_project({"tox.ini": ini}).run("le", "-p", "all", "-e", "py", "--no-capture")
    result.assert_failed()
    assert "--no-capture cannot be used with parallel mode" in str(result.code)


def test_run_always_sequential(tox_project: ToxProjectCreator, mocker: MockerFixture) -> None:
    """`tox run` always uses sequential execution (max_workers=1)."""
    mocked = mocker.patch("tox.session.cmd.run.sequential.execute")

    tox_project({"tox.ini": ""}).run("r", "-e", "py")

    mocked.assert_called_once()
    assert mocked.call_args[1]["max_workers"] == 1
    assert mocked.call_args[1]["live"] is True


def test_run_fail_fast_sequential(tox_project: ToxProjectCreator) -> None:
    """`tox run --fail-fast` should execute sequentially and stop on first failure."""
    proj = tox_project({
        "tox.toml": """
        [env_run_base]
        package = "skip"
        [env.env1]
        commands = [["python", "-c", "print('env1'); exit(0)"]]
        [env.env2]
        commands = [["python", "-c", "print('env2'); exit(1)"]]
        [env.env3]
        commands = [["python", "-c", "print('env3'); exit(0)"]]
        """
    })
    result = proj.run("r", "-e", "env1,env2,env3", "--fail-fast")
    assert result.code != 0
    assert "env1" in result.out
    assert "env2" in result.out
    assert "env3" not in result.out or "SKIP" in result.out


def test_run_does_not_support_parallel_flag(tox_project: ToxProjectCreator) -> None:
    """`tox run` does not accept `-p` flag (should fail with unrecognized argument)."""
    result = tox_project({"tox.ini": ""}).run("r", "-p", "2", "-e", "py")
    result.assert_failed()
    assert "unrecognized arguments" in result.out


def test_legacy_p_no_arg_uses_parallel(tox_project: ToxProjectCreator, mocker: MockerFixture) -> None:
    """legacy `-p` (no argument) uses parallel execution."""
    run_sequential = mocker.patch("tox.session.cmd.legacy.run_sequential")
    run_parallel = mocker.patch("tox.session.cmd.legacy.run_parallel")

    tox_project({"tox.ini": ""}).run("le", "-p", "-e", "py")

    assert run_sequential.call_count == 0
    assert run_parallel.call_count == 1
