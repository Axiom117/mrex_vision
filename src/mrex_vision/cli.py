"""Standalone command-line interface (runs without the microkernel)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import Callable

from . import __version__

_PIPELINES = ("embryo", "tool_tip", "mechanism_pose", "auto_lock", "calibration")


def _cmd_info(_args: argparse.Namespace) -> int:
    print(f"mrex_vision {__version__}")
    print("plugin_id: execution.vision")
    print("pipelines: " + ", ".join(_PIPELINES))
    return 0


def _cmd_check_config(args: argparse.Namespace) -> int:
    from .config import ConfigError, load_config

    try:
        load_config(args.path)
    except ConfigError as exc:
        print(f"invalid: {exc}", file=sys.stderr)
        return 1
    print("ok")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mrex-vision",
        description="mrex_vision standalone tools",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command")

    info = subparsers.add_parser("info", help="show module version and pipelines")
    info.set_defaults(handler=_cmd_info)

    check = subparsers.add_parser("check-config", help="validate a vision config file")
    check.add_argument("path")
    check.set_defaults(handler=_cmd_check_config)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler: Callable[[argparse.Namespace], int] | None = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 0
    return int(handler(args))
