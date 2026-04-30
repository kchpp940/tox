"""CLI behavior contract tests for tox run/parallel/legacy commands.

These tests enforce behavior contracts between the three command entry points:
1. `tox run` / `tox r` - sequential execution
2. `tox run-parallel` / `tox p` - parallel execution
3. `tox` (legacy) - switches between sequential/parallel based on -p flag

The goal is to prevent behavior drift and ensure consistent CLI semantics.

Run these tests with: pytest -m cli_contract
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tox.session.cmd.run import parallel
from tox.session.cmd.run.parallel import parse_num_processes
from tox.util.cpu import auto_detect_cpus

if TYPE_CHECKING:
    from pytest_mock import MockerFixture

    from tox.pytest import ToxProjectCreator


RUN_PARALLEL_P_HELP_FRAGMENTS = (
    "run tox environments in parallel",
    "all, auto - cpu count",
    "zero is turn off",
)

PARALLEL_LIVE_HELP_FRAGMENT = "connect to stdout while running environments"
PARALLEL_NO_SPINNER_HELP_FRAGMENT = "disable the spinner when running in parallel"


def test_parse_num_processes_all() -> None:
    """-p all should return None (unlimited)."""
    result = parse_num_processes("all")
    assert result is None, (
        "CONTRACT BROKEN: parse_num_processes('all') should return None, "
        f"got {result!r}"
    )


def test_parse_num_processes_auto() -> None:
    """-p auto should return auto_detect_cpus()."""
    result = parse_num_processes("auto")
    expected = auto_detect_cpus()
    assert isinstance(result, int), (
        "CONTRACT BROKEN: parse_num_processes('auto') should return an int, "
        f"got {result!r}"
    )
    assert result == expected, (
        "CONTRACT BROKEN: parse_num_processes('auto') should return auto_detect_cpus(), "
        f"got {result!r} instead of {expected}"
    )
    assert result > 0, f"CONTRACT BROKEN: auto should return positive int, got {result}"


def test_parse_num_processes_positive_number() -> None:
    """-p N should return N as integer."""
    for num in [1, 2, 4, 8, 16]:
        result = parse_num_processes(str(num))
        assert result == num, (
            f"CONTRACT BROKEN: parse_num_processes('{num}') should return {num}, "
            f"got {result!r}"
        )


def test_run_parallel_p_zero_uses_auto_cpu(
    tox_project: ToxProjectCreator, mocker: MockerFixture
) -> None:
    """tox p -p 0 should use auto_detect_cpus() for max_workers.

    CONTRACT: In run-parallel, -p 0 means "auto" (use CPU count).
    See parallel.py:94 - `max_workers=auto_detect_cpus() if option.parallel == 0 else option.parallel`
    """
    mocked_execute = mocker.patch.object(parallel, "execute")
    cpu_count = auto_detect_cpus()

    tox_project({"tox.ini": ""}).run("p", "-p", "0", "-e", "py")

    mocked_execute.assert_called_once()
    call_kwargs = mocked_execute.call_args.kwargs
    assert call_kwargs["max_workers"] == cpu_count, (
        "CONTRACT BROKEN: tox p -p 0 should use auto_detect_cpus(), "
        f"got {call_kwargs['max_workers']} instead of {cpu_count}"
    )


def test_legacy_p_zero_uses_sequential(
    tox_project: ToxProjectCreator, mocker: MockerFixture
) -> None:
    """tox -p 0 should use sequential mode.

    CONTRACT: In legacy mode, -p 0 means "turn off parallel" (use sequential).
    See legacy.py:115 - `if option.parallel != 0:  # only 0 means sequential`
    """
    mocked_run_sequential = mocker.patch("tox.session.cmd.legacy.run_sequential")
    mocked_run_parallel = mocker.patch("tox.session.cmd.legacy.run_parallel")

    tox_project({"tox.ini": ""}).run("-p", "0", "-e", "py")

    assert mocked_run_sequential.call_count == 1, (
        "CONTRACT BROKEN: tox -p 0 should use sequential mode, "
        f"but run_sequential was called {mocked_run_sequential.call_count} times"
    )
    assert mocked_run_parallel.call_count == 0, (
        "CONTRACT BROKEN: tox -p 0 should NOT use parallel mode, "
        f"but run_parallel was called {mocked_run_parallel.call_count} times"
    )


def test_legacy_p_nonzero_uses_parallel(
    tox_project: ToxProjectCreator, mocker: MockerFixture
) -> None:
    """tox -p 2 should use parallel mode.

    CONTRACT: In legacy mode, -p N (N != 0) means parallel mode.
    """
    mocked_run_sequential = mocker.patch("tox.session.cmd.legacy.run_sequential")
    mocked_run_parallel = mocker.patch("tox.session.cmd.legacy.run_parallel")

    tox_project({"tox.ini": ""}).run("-p", "2", "-e", "py")

    assert mocked_run_parallel.call_count == 1, (
        "CONTRACT BROKEN: tox -p 2 should use parallel mode, "
        f"but run_parallel was called {mocked_run_parallel.call_count} times"
    )
    assert mocked_run_sequential.call_count == 0, (
        "CONTRACT BROKEN: tox -p 2 should NOT use sequential mode, "
        f"but run_sequential was called {mocked_run_sequential.call_count} times"
    )


def test_run_parallel_p_all_uses_none(
    tox_project: ToxProjectCreator, mocker: MockerFixture
) -> None:
    """tox p -p all should pass max_workers=None to execute.

    CONTRACT: -p all means unlimited workers (uses number of envs).
    See common.py:318 - `max_workers = len(to_run_list) if max_workers is None else max_workers`
    """
    mocked_execute = mocker.patch.object(parallel, "execute")

    tox_project({"tox.ini": ""}).run("p", "-p", "all", "-e", "py")

    mocked_execute.assert_called_once()
    call_kwargs = mocked_execute.call_args.kwargs
    assert call_kwargs["max_workers"] is None, (
        "CONTRACT BROKEN: tox p -p all should use max_workers=None, "
        f"got {call_kwargs['max_workers']!r}"
    )


def test_run_parallel_p_auto_uses_cpu_count(
    tox_project: ToxProjectCreator, mocker: MockerFixture
) -> None:
    """tox p -p auto should pass max_workers=auto_detect_cpus() to execute."""
    mocked_execute = mocker.patch.object(parallel, "execute")
    cpu_count = auto_detect_cpus()

    tox_project({"tox.ini": ""}).run("p", "-p", "auto", "-e", "py")

    mocked_execute.assert_called_once()
    call_kwargs = mocked_execute.call_args.kwargs
    assert call_kwargs["max_workers"] == cpu_count, (
        "CONTRACT BROKEN: tox p -p auto should use auto_detect_cpus(), "
        f"got {call_kwargs['max_workers']} instead of {cpu_count}"
    )


def test_run_parallel_p_2_uses_2(
    tox_project: ToxProjectCreator, mocker: MockerFixture
) -> None:
    """tox p -p 2 should pass max_workers=2 to execute."""
    mocked_execute = mocker.patch.object(parallel, "execute")

    tox_project({"tox.ini": ""}).run("p", "-p", "2", "-e", "py")

    mocked_execute.assert_called_once()
    call_kwargs = mocked_execute.call_args.kwargs
    assert call_kwargs["max_workers"] == 2, (
        "CONTRACT BROKEN: tox p -p 2 should use max_workers=2, "
        f"got {call_kwargs['max_workers']}"
    )


def test_run_parallel_help_contains_key_fragments(tox_project: ToxProjectCreator) -> None:
    """tox p -h should contain expected help fragments."""
    outcome = tox_project({"tox.ini": ""}).run("p", "-h")
    outcome.assert_success()

    for fragment in RUN_PARALLEL_P_HELP_FRAGMENTS:
        assert fragment in outcome.out, (
            f"CONTRACT BROKEN: run-parallel help missing expected fragment: {fragment!r}\n"
            f"Full help output:\n{outcome.out}"
        )


def test_run_parallel_live_help(tox_project: ToxProjectCreator) -> None:
    """tox p -h should contain --parallel-live help."""
    outcome = tox_project({"tox.ini": ""}).run("p", "-h")
    outcome.assert_success()

    assert PARALLEL_LIVE_HELP_FRAGMENT in outcome.out, (
        f"CONTRACT BROKEN: run-parallel help missing --parallel-live fragment\n"
        f"Full help output:\n{outcome.out}"
    )


def test_run_parallel_no_spinner_help(tox_project: ToxProjectCreator) -> None:
    """tox p -h should contain --parallel-no-spinner help."""
    outcome = tox_project({"tox.ini": ""}).run("p", "-h")
    outcome.assert_success()

    assert PARALLEL_NO_SPINNER_HELP_FRAGMENT in outcome.out, (
        f"CONTRACT BROKEN: run-parallel help missing --parallel-no-spinner fragment\n"
        f"Full help output:\n{outcome.out}"
    )


def test_legacy_subcommand_help_contains_parallel_flags(tox_project: ToxProjectCreator) -> None:
    """tox le -h (legacy subcommand) should contain parallel flags help.

    CONTRACT: legacy subcommand help should include parallel options.
    """
    outcome = tox_project({"tox.ini": ""}).run("le", "-h")
    outcome.assert_success()

    for fragment in RUN_PARALLEL_P_HELP_FRAGMENTS:
        assert fragment in outcome.out, (
            f"CONTRACT BROKEN: legacy subcommand help missing expected fragment: {fragment!r}\n"
            f"Full help output:\n{outcome.out}"
        )


def test_no_capture_with_run_parallel_fails(tox_project: ToxProjectCreator) -> None:
    """tox p --no-capture should fail with clear error.

    CONTRACT: The error message should be in result.code (from SystemExit).
    """
    ini = "[testenv]\npackage=skip\ncommands=python --version"
    result = tox_project({"tox.ini": ini}).run("p", "-e", "py", "--no-capture")

    result.assert_failed()
    expected_msg = "--no-capture cannot be used with parallel mode"

    assert expected_msg in str(result.code), (
        f"CONTRACT BROKEN: --no-capture with parallel should fail with: {expected_msg!r}\n"
        f"Got: code={result.code!r}, out={result.out!r}, err={result.err!r}"
    )


def test_no_capture_short_flag_with_run_parallel_fails(tox_project: ToxProjectCreator) -> None:
    """tox p -i should fail with clear error."""
    ini = "[testenv]\npackage=skip\ncommands=python --version"
    result = tox_project({"tox.ini": ini}).run("p", "-e", "py", "-i")

    result.assert_failed()
    expected_msg = "--no-capture cannot be used with parallel mode"

    assert expected_msg in str(result.code), (
        f"CONTRACT BROKEN: -i with parallel should fail with: {expected_msg!r}\n"
        f"Got: code={result.code!r}, out={result.out!r}, err={result.err!r}"
    )


def test_no_capture_with_legacy_parallel_fails(tox_project: ToxProjectCreator) -> None:
    """tox -p 2 --no-capture should fail with clear error."""
    ini = "[testenv]\npackage=skip\ncommands=python --version"
    result = tox_project({"tox.ini": ini}).run("-p", "2", "-e", "py", "--no-capture")

    result.assert_failed()
    expected_msg = "--no-capture cannot be used with parallel mode"

    assert expected_msg in str(result.code), (
        f"CONTRACT BROKEN: tox -p 2 --no-capture should fail with: {expected_msg!r}\n"
        f"Got: code={result.code!r}, out={result.out!r}, err={result.err!r}"
    )


def test_parallel_live_disables_spinner(
    tox_project: ToxProjectCreator, mocker: MockerFixture
) -> None:
    """tox p --parallel-live should set has_spinner=False.

    CONTRACT: --parallel-live implies no spinner.
    See parallel.py:95 - `has_spinner=option.parallel_no_spinner is False and option.parallel_live is False`
    """
    mocked_execute = mocker.patch.object(parallel, "execute")

    tox_project({"tox.ini": ""}).run("p", "--parallel-live", "-e", "py")

    mocked_execute.assert_called_once()
    call_kwargs = mocked_execute.call_args.kwargs
    assert call_kwargs["has_spinner"] is False, (
        "CONTRACT BROKEN: --parallel-live should disable spinner (has_spinner=False), "
        f"got has_spinner={call_kwargs['has_spinner']}"
    )
    assert call_kwargs["live"] is True, (
        "CONTRACT BROKEN: --parallel-live should set live=True, "
        f"got live={call_kwargs['live']}"
    )


def test_parallel_no_spinner_disables_spinner(
    tox_project: ToxProjectCreator, mocker: MockerFixture
) -> None:
    """tox p --parallel-no-spinner should set has_spinner=False."""
    mocked_execute = mocker.patch.object(parallel, "execute")

    tox_project({"tox.ini": ""}).run("p", "--parallel-no-spinner", "-e", "py")

    mocked_execute.assert_called_once()
    call_kwargs = mocked_execute.call_args.kwargs
    assert call_kwargs["has_spinner"] is False, (
        "CONTRACT BROKEN: --parallel-no-spinner should disable spinner (has_spinner=False), "
        f"got has_spinner={call_kwargs['has_spinner']}"
    )


def test_default_spinner_enabled_non_ci(
    tox_project: ToxProjectCreator, mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """tox p (default) should have spinner enabled when not in CI."""
    mocked_execute = mocker.patch.object(parallel, "execute")
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)

    tox_project({"tox.ini": ""}).run("p", "-e", "py")

    mocked_execute.assert_called_once()
    call_kwargs = mocked_execute.call_args.kwargs
    assert call_kwargs["has_spinner"] is True, (
        "CONTRACT BROKEN: default run-parallel should have spinner enabled (has_spinner=True) "
        f"when not in CI, got has_spinner={call_kwargs['has_spinner']}"
    )


def test_ci_enables_parallel_no_spinner_default(
    tox_project: ToxProjectCreator, mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In CI, tox p should have has_spinner=False by default.

    CONTRACT: In CI environment, spinner is disabled by default.
    See parallel.py:32 - `parallel_flags(our, ..., default_spinner=is_ci())`
    and parallel.py:81 - `default=default_spinner` for --parallel-no-spinner
    """
    mocked_execute = mocker.patch.object(parallel, "execute")
    monkeypatch.setenv("CI", "1")

    tox_project({"tox.ini": ""}).run("p", "-e", "py")

    mocked_execute.assert_called_once()
    call_kwargs = mocked_execute.call_args.kwargs
    assert call_kwargs["has_spinner"] is False, (
        "CONTRACT BROKEN: In CI, run-parallel should have spinner disabled (has_spinner=False) "
        f"by default, got has_spinner={call_kwargs['has_spinner']}"
    )


def test_github_actions_enables_parallel_no_spinner_default(
    tox_project: ToxProjectCreator, mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In GitHub Actions, tox p should have has_spinner=False by default."""
    mocked_execute = mocker.patch.object(parallel, "execute")
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")

    tox_project({"tox.ini": ""}).run("p", "-e", "py")

    mocked_execute.assert_called_once()
    call_kwargs = mocked_execute.call_args.kwargs
    assert call_kwargs["has_spinner"] is False, (
        "CONTRACT BROKEN: In GitHub Actions, run-parallel should have spinner disabled "
        f"(has_spinner=False) by default, got has_spinner={call_kwargs['has_spinner']}"
    )


def test_legacy_ci_does_not_force_parallel(
    tox_project: ToxProjectCreator, mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In CI, legacy mode without -p should still use sequential.

    CONTRACT: CI only affects spinner default, not the sequential/parallel choice.
    """
    mocked_run_sequential = mocker.patch("tox.session.cmd.legacy.run_sequential")
    mocked_run_parallel = mocker.patch("tox.session.cmd.legacy.run_parallel")
    monkeypatch.setenv("CI", "1")

    tox_project({"tox.ini": ""}).run("-e", "py")

    assert mocked_run_sequential.call_count == 1, (
        "CONTRACT BROKEN: In CI without -p flag, legacy should still use sequential mode"
    )
    assert mocked_run_parallel.call_count == 0, (
        "CONTRACT BROKEN: CI should not force parallel mode in legacy"
    )


def test_sequential_fail_fast_stops_on_failure(tox_project: ToxProjectCreator) -> None:
    """tox run --fail-fast should stop after first failure.

    CONTRACT: In sequential mode, fail-fast stops after first failed env.
    """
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

    assert result.code != 0, "fail-fast test should fail"
    assert "env1" in result.out, "env1 should have run"
    assert "env2" in result.out, "env2 should have run"
    assert "SKIP" in result.out, "env3 should be skipped due to fail-fast"


def test_parallel_fail_fast_stops_on_failure(tox_project: ToxProjectCreator) -> None:
    """tox p --fail-fast should cancel pending envs on failure.

    CONTRACT: In parallel mode, fail-fast cancels pending futures.
    """
    proj = tox_project({
        "tox.toml": """
        [env_run_base]
        package = "skip"
        [env.env1]
        commands = [["python", "-c", "exit(0)"]]
        [env.env2]
        depends = ["env1"]
        commands = [["python", "-c", "exit(1)"]]
        [env.env3]
        depends = ["env2"]
        commands = [["python", "-c", "exit(0)"]]
        [env.env4]
        depends = ["env3"]
        commands = [["python", "-c", "exit(0)"]]
        """
    })
    result = proj.run("p", "-e", "env1,env2,env3,env4", "--fail-fast")

    assert result.code != 0, "fail-fast test should fail"
    assert "env1" in result.out, "env1 should have run"
    assert "env2" in result.out, "env2 should have run"
    assert "SKIP" in result.out, "env3/env4 should be skipped due to fail-fast"


def test_legacy_sequential_fail_fast_behavior(tox_project: ToxProjectCreator) -> None:
    """tox --fail-fast (sequential) should behave like tox run --fail-fast."""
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
    result = proj.run("-e", "env1,env2,env3", "--fail-fast")

    assert result.code != 0, "fail-fast test should fail"
    assert "env1" in result.out, "env1 should have run"
    assert "env2" in result.out, "env2 should have run"
    assert "SKIP" in result.out, "env3 should be skipped due to fail-fast"


def test_run_uses_sequential_execution(
    tox_project: ToxProjectCreator, mocker: MockerFixture
) -> None:
    """tox run should call run_sequential.

    CONTRACT: See sequential.py:24-25
    """
    mocked_run_sequential = mocker.patch("tox.session.cmd.run.sequential.run_sequential")

    tox_project({"tox.ini": ""}).run("r", "-e", "py")

    mocked_run_sequential.assert_called_once()


def test_run_parallel_default_uses_auto_cpu(
    tox_project: ToxProjectCreator, mocker: MockerFixture
) -> None:
    """tox p (default) should use auto_detect_cpus() for max_workers.

    CONTRACT: See parallel.py:24 - DEFAULT_PARALLEL = "auto"
    """
    mocked_execute = mocker.patch.object(parallel, "execute")
    cpu_count = auto_detect_cpus()

    tox_project({"tox.ini": ""}).run("p", "-e", "py")

    mocked_execute.assert_called_once()
    call_kwargs = mocked_execute.call_args.kwargs
    assert call_kwargs["max_workers"] == cpu_count, (
        "CONTRACT BROKEN: tox p (default) should use auto_detect_cpus(), "
        f"got {call_kwargs['max_workers']} instead of {cpu_count}"
    )


def test_legacy_default_uses_sequential(
    tox_project: ToxProjectCreator, mocker: MockerFixture
) -> None:
    """tox (default, no -p) should use sequential mode."""
    mocked_run_sequential = mocker.patch("tox.session.cmd.legacy.run_sequential")
    mocked_run_parallel = mocker.patch("tox.session.cmd.legacy.run_parallel")

    tox_project({"tox.ini": ""}).run("-e", "py")

    assert mocked_run_sequential.call_count == 1, (
        "CONTRACT BROKEN: tox (default) should use sequential mode"
    )
    assert mocked_run_parallel.call_count == 0, (
        "CONTRACT BROKEN: tox (default) should NOT use parallel mode"
    )


pytestmark = pytest.mark.cli_contract
