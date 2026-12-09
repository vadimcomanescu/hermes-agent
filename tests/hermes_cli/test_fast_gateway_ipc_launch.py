from __future__ import annotations

import argparse
import sys

import pytest

import hermes_cli.config as config_mod
import hermes_cli.main as main_mod
from hermes_cli.subcommands.gateway import build_gateway_ipc_parser, build_gateway_parser


def _noop(_args) -> None:
    return None


@pytest.mark.parametrize(
    ("verb", "argv"),
    [
        ("ensure", ["--json", "--timeout", "15"]),
        ("attach", ["--json", "--start", "--timeout", "30"]),
        ("attach", ["--json", "--recover"]),
        ("service-status", ["--json"]),
        ("tickets", ["--json", "--probe"]),
        ("tickets", ["--serve"]),
    ],
)
def test_lean_gateway_ipc_parsers_match_full_subcommand_parser(verb: str, argv: list[str]) -> None:
    root = argparse.ArgumentParser()
    subparsers = root.add_subparsers(dest="command")
    build_gateway_parser(subparsers, cmd_gateway=_noop, cmd_proxy=_noop, cmd_gateway_enroll=_noop)
    lean = build_gateway_ipc_parser(verb)

    assert vars(lean.parse_args(argv)) == vars(root.parse_args(["gateway", verb, *argv]))


def test_fast_gateway_ipc_launch_dispatches_only_unambiguous_verbs(monkeypatch) -> None:
    captured = []
    monkeypatch.setattr(config_mod, "get_container_exec_info", lambda: None)
    monkeypatch.setattr(main_mod, "run_command", lambda args: captured.append(args) or 0)

    monkeypatch.setattr(sys, "argv", ["hermes", "gateway", "ensure", "--json", "--timeout", "12"])
    assert main_mod._try_fast_gateway_ipc_launch() is True
    assert (captured[0].command, captured[0].gateway_command, captured[0].json, captured[0].timeout) == (
        "gateway", "ensure", True, "12",
    )

    # Non-zero handler return code must exit with that status code.
    monkeypatch.setattr(main_mod, "run_command", lambda args: 5)
    monkeypatch.setattr(sys, "argv", ["hermes", "gateway", "attach", "--json", "--start"])
    with pytest.raises(SystemExit) as excinfo:
        main_mod._try_fast_gateway_ipc_launch()
    assert excinfo.value.code == 5

    monkeypatch.setattr(main_mod, "run_command", lambda args: captured.append(args) or 0)
    # Every ambiguous shape falls back to the full parser: unknown flags, help, missing required
    # mode, mutually exclusive conflict, non-IPC gateway subcommands, opt-out, and container routing.
    for argv in (
        ["gateway", "ensure", "--future-flag"],
        ["gateway", "ensure", "--help"],
        ["gateway", "attach", "--start", "--recover"],
        ["gateway", "tickets", "--json"],
        ["gateway", "run"],
        ["gateway", "status"],
        ["chat"],
    ):
        monkeypatch.setattr(sys, "argv", ["hermes", *argv])
        assert main_mod._try_fast_gateway_ipc_launch() is False

    monkeypatch.setenv("HERMES_DISABLE_FAST_GATEWAY_IPC_LAUNCH", "1")
    monkeypatch.setattr(sys, "argv", ["hermes", "gateway", "ensure", "--json"])
    assert main_mod._try_fast_gateway_ipc_launch() is False
    monkeypatch.delenv("HERMES_DISABLE_FAST_GATEWAY_IPC_LAUNCH")

    monkeypatch.setattr(config_mod, "get_container_exec_info", lambda: {"name": "managed"})
    assert main_mod._try_fast_gateway_ipc_launch() is False
    assert len(captured) == 1


def test_main_skips_truststore_and_full_parser_for_fast_gateway_ipc(monkeypatch) -> None:
    from agent import ssl_verify
    from hermes_cli import boot_bootstrap, venv_sync

    calls: list[str] = []
    monkeypatch.setattr(ssl_verify, "install_truststore", lambda: calls.append("truststore") or True)
    monkeypatch.setattr(main_mod, "_build_cli_parser", lambda: calls.append("full_parser"))
    monkeypatch.setattr(main_mod, "_sweep_stale_bytecode_if_checkout_changed", lambda: None)
    monkeypatch.setattr(main_mod, "_recover_update_debts_on_startup", lambda: None)
    monkeypatch.setattr(boot_bootstrap, "maybe_run_boot_bootstrap", lambda _root: None)
    monkeypatch.setattr(venv_sync, "check_runtime", lambda _root: None)
    monkeypatch.setattr(config_mod, "get_container_exec_info", lambda: None)
    monkeypatch.setattr(main_mod, "run_command", lambda args: calls.append(f"run:{args.gateway_command}") or 0)

    monkeypatch.setattr(sys, "argv", ["hermes", "gateway", "ensure", "--json"])
    main_mod.main()
    assert calls == ["run:ensure"]
