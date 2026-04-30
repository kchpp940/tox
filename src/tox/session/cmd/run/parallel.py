"""Run tox environments in parallel."""

from __future__ import annotations

from argparse import ArgumentParser, ArgumentTypeError
from typing import TYPE_CHECKING

from tox.plugin import impl
from tox.session.env_select import CliEnv, register_env_select_flags
from tox.util.ci import is_ci
from tox.util.cpu import auto_detect_cpus

from .common import env_run_create_flags, execute

if TYPE_CHECKING:
    from argparse import Namespace

    from tox.config.cli.parser import ToxParser
    from tox.session.state import State


ENV_VAR_KEY = "TOX_PARALLEL_ENV"
OFF_VALUE = 0
DEFAULT_PARALLEL = "auto"


class ParallelHelp:
    PARALLEL = (
        "run tox environments in parallel, the argument controls limit: all,"
        " auto - cpu count, some positive number, zero is turn off"
    )
    PARALLEL_LIVE = "connect to stdout while running environments"
    PARALLEL_NO_SPINNER = "disable the spinner when running in parallel, enabled by default in CI"


def parse_num_processes(str_value: str) -> int | None:
    if str_value == "all":
        return None
    if str_value == "auto":
        return auto_detect_cpus()
    try:
        value = int(str_value)
    except ValueError as exc:
        msg = f"value must be a positive number, is {str_value!r}"
        raise ArgumentTypeError(msg) from exc
    if value < 0:
        msg = f"value must be positive, is {value!r}"
        raise ArgumentTypeError(msg)
    return value


def parallel_flags(
    our: ArgumentParser,
    default_parallel: int | str,
    no_args: bool = False,
    *,
    default_spinner: bool = False,
) -> None:
    our.add_argument(
        "-p",
        "--parallel",
        dest="parallel",
        help=ParallelHelp.PARALLEL,
        action="store",
        type=parse_num_processes,
        default=default_parallel,
        metavar="VAL",
        **({"nargs": "?"} if no_args else {}),
    )
    our.add_argument(
        "-o",
        "--parallel-live",
        action="store_true",
        dest="parallel_live",
        help=ParallelHelp.PARALLEL_LIVE,
    )
    our.add_argument(
        "--parallel-no-spinner",
        action="store_true",
        dest="parallel_no_spinner",
        default=default_spinner,
        help=ParallelHelp.PARALLEL_NO_SPINNER,
    )


def calculate_has_spinner(parallel_no_spinner: bool, parallel_live: bool) -> bool:
    return parallel_no_spinner is False and parallel_live is False


def calculate_max_workers_run_parallel(parallel_value: int | None) -> int | None:
    return auto_detect_cpus() if parallel_value == 0 else parallel_value


def legacy_should_use_parallel(options: Namespace) -> bool:
    return options.parallel != OFF_VALUE


def validate_no_capture_for_parallel(options: Namespace) -> None:
    if options.no_capture:
        msg = "--no-capture cannot be used with parallel mode"
        raise SystemExit(msg)


@impl
def tox_add_option(parser: ToxParser) -> None:
    our = parser.add_command("run-parallel", ["p"], "run environments in parallel", run_parallel)
    register_env_select_flags(our, default=CliEnv())
    env_run_create_flags(our, mode="run-parallel")
    parallel_flags(our, default_parallel=DEFAULT_PARALLEL, default_spinner=is_ci())


def run_parallel(state: State) -> int:
    option = state.conf.options
    validate_no_capture_for_parallel(option)
    return execute(
        state,
        max_workers=calculate_max_workers_run_parallel(option.parallel),
        has_spinner=calculate_has_spinner(option.parallel_no_spinner, option.parallel_live),
        live=option.parallel_live,
    )
