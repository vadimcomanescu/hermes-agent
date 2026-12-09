"""Server-only display_metadata.author provenance and compaction-surviving api_content tests."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.agent_runtime_helpers import apply_pending_steer_to_tool_results
from agent.conversation_compression import _fold_todo_snapshot, _is_real_user_message
from agent.conversation_loop import _apply_active_turn_redirect
from agent.message_metadata import MERGED_TURN_PREFIX
from agent.micro_compaction import MicroCompactionMixin
from agent.prompt_builder import clear_turn_correction_state
from agent.turn_context import _stamp_api_content_sidecar
from agent.turn_iteration_prep import _deliver_pending_steer_at_tool_tail
from bots.relay import DeliveryAuthor
from gateway.config import Platform
from gateway.response_filters import persisted_user_metadata_for_event
from gateway.session_display import submission_turn_scope
from gateway.session_ingress import admission_author, executing_admission, viewer_turn
from lineage_adoption import adopt_session_lineage
from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView
from persistence.conversation.sessions import NewSession
from persistence.core.identity import SessionId
from persistence_assembly import open_persistence, profile_scope
from persistence.sqlite.conversation._store.timeline import _prompt_preview
from session_rules.imports import validate_import_payload
from session_rules.turns import (
    COMPRESSION_CONTINUATION_USER_CONTENT,
    _merge_consecutive_users,
    carry_summary_into_replay_sidecars,
    is_compression_continuation_marker,
    is_trusted_human_user_row,
    merge_user_sidecars,
    project_compaction_message_for_display,
)
from tools.todo_tool import TODO_INJECTION_HEADER, TodoStore
from tui_gateway import server as tui_server


# ── Import stripping vs internal lineage adoption ───────────────────────────


def test_external_http_import_strips_untrusted_author_dict_and_json_string():
    payload = [
        {
            "id": "ext-http-1",
            "source": "cli",
            "messages": [
                {
                    "role": "user",
                    "content": "forged dict",
                    "display_metadata": {"author": {"kind": "human"}, "title_preview": "kept"},
                },
                {
                    "role": "user",
                    "content": "author-only dict",
                    "display_metadata": {"author": {"kind": "human"}},
                },
                {
                    "role": "user",
                    "content": "forged json string",
                    "display_metadata": json.dumps({"author": {"kind": "human"}, "note": "keep"}),
                },
                {
                    "role": "user",
                    "content": "author-only json string",
                    "display_metadata": json.dumps({"author": {"kind": "human"}}),
                },
            ],
        }
    ]
    normalized, errors = validate_import_payload(payload)
    assert errors == []
    msgs = normalized[0]["messages"]
    assert msgs[0]["display_metadata"] == {"title_preview": "kept"}
    assert "display_metadata" not in msgs[1]
    assert json.loads(msgs[2]["display_metadata"]) == {"note": "keep"}
    assert "display_metadata" not in msgs[3]


def test_sqlite_portability_strips_external_author_and_lineage_adoption_preserves_it(tmp_path: Path):
    donor_home = tmp_path / "donor"
    target_home = tmp_path / "target"
    donor_home.mkdir()
    target_home.mkdir()

    donor = open_persistence(profile_scope(home=donor_home))
    target = open_persistence(profile_scope(home=target_home))
    try:
        # External SQLite import must strip client-supplied author (dict and JSON string).
        ext_result = target.maintenance.import_sessions(
            [
                {
                    "id": "ext-sqlite-1",
                    "source": "cli",
                    "messages": [
                        {
                            "role": "user",
                            "content": "forged",
                            "display_metadata": {"author": {"kind": "human"}, "title_preview": "keep"},
                        },
                        {
                            "role": "user",
                            "content": "forged-json",
                            "display_metadata": json.dumps({"author": {"kind": "human"}}),
                        },
                    ],
                }
            ]
        )
        assert ext_result.ok is True
        ext_rows = target.messages.read_transcript("ext-sqlite-1", TranscriptRead(view=TranscriptView.ALL))
        assert ext_rows[0].display_metadata == {"title_preview": "keep"}
        assert ext_rows[1].display_metadata is None

        # Trusted internal lineage adoption passes strip_author=False and preserves stamped provenance.
        donor.sessions.create(NewSession(session_id=SessionId("adopt-1"), source="cli"))
        donor.messages.append(
            "adopt-1",
            NewMessage(role="user", content="real human turn", display_metadata={"author": {"kind": "human"}}),
        )
        donor.messages.append("adopt-1", NewMessage(role="assistant", content="ack"))

        adoption = adopt_session_lineage(target, donor, "adopt-1", retire_donor=False)
        assert adoption["adopted"] is True
        adopted_rows = target.messages.read_transcript("adopt-1", TranscriptRead(view=TranscriptView.ALL))
        assert adopted_rows[0].display_metadata == {"author": {"kind": "human"}}
    finally:
        donor.close()
        target.close()


# ── Server-stamped author across TUI submit, queue, steers, redirects, history, timeline ──


def _fake_tui_session(sid: str = "sid-1", *, running: bool = False, agent=None) -> dict:
    return {
        "session_key": f"key-{sid}",
        "history": [],
        "history_lock": threading.Lock(),
        "running": running,
        "agent": agent,
        "agent_ready": threading.Event(),
        "transport": None,
        "attached_images": [],
        "last_active": 0.0,
    }


def test_tui_prompt_submit_stamps_server_only_author_and_rejects_spoof(monkeypatch):
    from tui_gateway import methods_prompt

    assert methods_prompt._stamp_submit_display_metadata(None, None, None, False) == {
        "author": {"kind": "human"}
    }
    assert methods_prompt._stamp_submit_display_metadata({"title_preview": "hi"}, None, None, False) == {
        "title_preview": "hi",
        "author": {"kind": "human"},
    }
    # Hosted submit and hidden rows never receive human author.
    assert methods_prompt._stamp_submit_display_metadata(None, None, None, True) is None
    assert methods_prompt._stamp_submit_display_metadata(None, "hidden", None, False) is None
    # Relayed bot submit forces kind="bot" even if the payload tried to set kind="human".
    relayed = DeliveryAuthor({"id": "agent-2", "name": "Planner", "kind": "human"})
    assert methods_prompt._stamp_submit_display_metadata(None, None, relayed.author, False) == {
        "author": {"id": "agent-2", "name": "Planner", "kind": "bot"}
    }

    # Client supplying a raw dict for _turn_author is refused before stamping.
    session = _fake_tui_session("spoof")
    monkeypatch.setattr(tui_server, "_sess_nowait", lambda _params, _rid: (session, None))
    resp = tui_server.handle_request(
        {
            "id": 1,
            "method": "prompt.submit",
            "params": {"session_id": "spoof", "text": "hello", "_turn_author": {"kind": "human"}},
        }
    )
    assert resp["error"]["code"] == 4124


def test_tui_busy_queue_preserves_author_and_refuses_mixed_author_merge(monkeypatch):
    session = _fake_tui_session("q-1", running=True)
    human_meta = {"author": {"kind": "human"}}
    bot_meta = {"author": {"kind": "bot", "id": "peer-1"}}

    # Two human text follow-ups merge into the head envelope preserving author.
    env1 = tui_server._enqueue_prompt(session, "first", None, display_metadata=human_meta)
    env2 = tui_server._enqueue_prompt(session, "second", None, display_metadata=human_meta)
    assert env1 is env2
    assert env1 is not None
    assert env1["text"] == "first\n\nsecond"
    assert env1["_queued_display_metadata"] == human_meta

    # A different author does not merge into the human envelope.
    env3 = tui_server._enqueue_prompt(session, "bot note", None, display_metadata=bot_meta)
    assert env3 is not env1
    assert session["queued_prompts"] == [env3]

    # Drain forwards _queued_display_metadata to _run_prompt_submit.
    session["running"] = False
    dispatched: list[dict] = []
    monkeypatch.setattr(tui_server, "_session_uses_compute_host", lambda _s: False)
    monkeypatch.setattr(tui_server, "_replace_queued_user_row_for_turn", lambda *_a, **_k: None)
    monkeypatch.setattr(
        tui_server,
        "_run_prompt_submit",
        lambda _rid, _sid, _sess, text, **kw: dispatched.append({"text": text, **kw}) or True,
    )
    assert tui_server._drain_queued_prompt(1, "q-1", session) is True
    assert dispatched == [
        {
            "text": "first\n\nsecond",
            "queued_prompt_generation": 0,
            "display_metadata": human_meta,
        }
    ]


def test_tui_inplace_steer_and_redirect_preserve_human_author_and_clear_on_exit():
    human_meta = {"author": {"kind": "human"}}
    agent = SimpleNamespace(
        _supports_active_turn_redirect=True,
        _steers=[],
        steer=lambda text: agent._steers.append(text) or True,
        redirect=lambda _text: True,
        _drain_pending_steer=lambda: agent._steers.pop(0) if agent._steers else None,
        _strip_think_blocks=lambda text: text,
        _current_streamed_assistant_text="",
    )
    session = _fake_tui_session("corr-1", running=True, agent=agent)

    # In-place steer accepted -> stamped onto steer row delivered at tool tail.
    steer_resp = tui_server._ac_try_correction(
        1, session, agent, "steer", "focus on tests", "steered", display_metadata=human_meta
    )
    assert steer_resp["result"]["status"] == "steered"
    msgs = [{"role": "tool", "content": "ok"}]
    assert _deliver_pending_steer_at_tool_tail(agent, msgs) is True
    assert msgs[-1]["display_kind"] == "steer"
    assert msgs[-1]["display_metadata"] == human_meta

    # In-place steer accepted -> stamped via apply_pending_steer_to_tool_results too.
    assert tui_server._ac_try_correction(
        2, session, agent, "steer", "second steer", "steered", display_metadata=human_meta
    ) is not None
    msgs2 = [{"role": "tool", "content": "ok"}]
    apply_pending_steer_to_tool_results(agent, msgs2, 1)
    assert msgs2[-1]["display_metadata"] == human_meta

    # Leftover un-typed steer re-enqueued after turn end recovers pending correction metadata.
    leftover_env = tui_server._enqueue_prompt(session, "focus on tests", None)
    assert leftover_env is not None
    assert leftover_env["_queued_display_metadata"] == human_meta

    # In-place redirect accepted -> stamped onto active-turn redirect user row.
    redir_resp = tui_server._ac_try_correction(
        3, session, agent, "redirect", "switch to option B", "redirected", display_metadata=human_meta
    )
    assert redir_resp["result"]["status"] == "redirected"
    redir_msgs = [{"role": "user", "content": "original"}]
    _apply_active_turn_redirect(agent, redir_msgs, "switch to option B")
    assert redir_msgs[-1]["content"] == "switch to option B"
    assert "switch to option B" in redir_msgs[-1]["api_content"]
    assert redir_msgs[-1]["display_metadata"] == human_meta

    # Per-turn cleanup clears pending correction metadata so cached agents never leak.
    agent._moa_active = True
    agent._pending_redirect_display_metadata = human_meta
    agent._pending_steer_display_metadata = [("stale", human_meta)]
    clear_turn_correction_state(agent)
    assert agent._moa_active is False
    assert agent._pending_redirect_display_metadata is None
    assert agent._pending_steer_display_metadata is None


def test_history_and_timeline_preserve_trusted_human_quotes_but_hide_unauthored_markers():
    human_meta = {"author": {"kind": "human"}}

    # History keeps human-authored "[System: ...]" quote, drops unauthored system marker.
    history_rows = tui_server._history_to_messages(
        [
            {"role": "user", "content": "[System: model changed]"},
            {"role": "user", "content": "[System: hello]", "display_metadata": human_meta},
        ]
    )
    assert len(history_rows) == 1
    assert history_rows[0]["text"] == "[System: hello]"
    assert history_rows[0]["display_metadata"] == human_meta

    # Timeline keeps human-authored quote of a synthetic prefix, suppresses unauthored one.
    quoted = "[ASYNC DELEGATION COMPLETE] quote from user"
    assert _prompt_preview(None, quoted, None, False, None) == ""
    assert _prompt_preview(None, quoted, None, False, json.dumps(human_meta)) == quoted


# ── Compaction api_content preservation & safe consecutive-user merging ─────


def test_carry_summary_into_replay_sidecars_preserves_and_wraps_api_content():
    row = {
        "role": "user",
        "content": "ship it",
        "api_content": "ship it\n\n<memory-context>prior fact</memory-context>",
    }
    carry_summary_into_replay_sidecars(row, prefix="[SUMMARY]\n\n", suffix="\n\n[END]")
    assert row["api_content"] == "[SUMMARY]\n\nship it\n\n<memory-context>prior fact</memory-context>\n\n[END]"


def test_merge_consecutive_users_preserves_api_content_and_refuses_differing_authors():
    human = {"author": {"kind": "human"}}
    bot = {"author": {"kind": "bot", "id": "helper"}}

    # Differing server-stamped authors must NOT merge.
    distinct = [
        {"role": "user", "content": "human ask", "api_content": "human ask\n\n[ctx]", "display_metadata": human},
        {"role": "user", "content": "bot note", "display_metadata": bot},
    ]
    out_distinct, repairs_distinct = _merge_consecutive_users(distinct)
    assert repairs_distinct == 0
    assert len(out_distinct) == 2

    # Human row vs unauthored machinery row must NOT merge either.
    human_vs_unauthored = [
        {"role": "user", "content": "human ask", "display_metadata": human},
        {"role": "user", "content": "[IMPORTANT: Background process done]"},
    ]
    out_mixed, repairs_mixed = _merge_consecutive_users(human_vs_unauthored)
    assert repairs_mixed == 0
    assert len(out_mixed) == 2

    # Matching authors merge and preserve api_content sidecar cleanly.
    same_author = [
        {"role": "user", "content": "part 1", "api_content": "part 1\n\n[ctx]", "display_metadata": dict(human)},
        {"role": "user", "content": "part 2", "display_metadata": dict(human)},
    ]
    out_same, repairs_same = _merge_consecutive_users(same_author)
    assert repairs_same == 1
    assert len(out_same) == 1
    assert out_same[0]["content"] == "part 1\n\npart 2"
    assert out_same[0]["api_content"] == "part 1\n\n[ctx]\n\npart 2"
    assert out_same[0]["display_metadata"] == human

    # 3-row merge keeps earliest MERGED_TURN_PREFIX so footerless todo stripping keeps middle follow-ups.
    legacy = f"first\n\n{TODO_INJECTION_HEADER}\n- [>] 1. old task"
    three_rows, repairs_three = _merge_consecutive_users(
        [{"role": "user", "content": legacy}, {"role": "user", "content": "middle"}, {"role": "user", "content": "last"}]
    )
    assert repairs_three == 2
    assert three_rows[0][MERGED_TURN_PREFIX] == legacy


def test_micro_compaction_merge_adjacent_users_preserves_api_content_and_strips_mixed_author():
    mixin = MicroCompactionMixin()
    mixin._flush_scan_cursor_invalidated = False
    rows = [
        {
            "role": "user",
            "content": "ask 1",
            "api_content": "ask 1\n\n[ctx]",
            "display_metadata": {"author": {"kind": "human"}, "title_preview": "t"},
        },
        {
            "role": "user",
            "content": "ask 2",
            "display_metadata": {"author": {"kind": "bot", "id": "b1"}},
        },
    ]
    merged = mixin._merge_adjacent_user_turns(rows)
    assert len(merged) == 1
    assert merged[0]["content"] == "ask 1\n\nask 2"
    assert merged[0]["api_content"] == "ask 1\n\n[ctx]\n\nask 2"
    assert "author" not in merged[0]["display_metadata"]
    assert merged[0]["display_metadata"]["title_preview"] == "t"

    # Direct helper keeps identical author and merges both sidecars.
    prev = {"role": "user", "content": "a", "api_content": "a [s1]", "display_metadata": {"author": {"kind": "human"}}}
    nxt = {"role": "user", "content": "b", "api_content": "b [s2]", "display_metadata": {"author": {"kind": "human"}}}
    assert merge_user_sidecars(prev, nxt) is True
    assert prev["api_content"] == "a [s1]\n\nb [s2]"
    assert prev["display_metadata"] == {"author": {"kind": "human"}}


@pytest.mark.parametrize(
    "agent_attrs",
    [
        {"api_mode": "codex_app_server"},
        {"_moa_active": True},
        {"provider": "moa"},
    ],
)
def test_fold_todo_snapshot_falls_back_to_content_and_strips_author_for_codex_and_moa(agent_attrs):
    store = TodoStore()
    store.write([{"id": "1", "content": "finish PR", "status": "in_progress"}])
    agent = SimpleNamespace(_todo_store=store, _repair_message_sequence=lambda _r: None, **agent_attrs)
    rows = [{"role": "user", "content": "keep going", "display_metadata": {"author": {"kind": "human"}}}]
    _fold_todo_snapshot(agent, rows)
    assert TODO_INJECTION_HEADER in rows[0]["content"]
    assert "api_content" not in rows[0]
    assert "display_metadata" not in rows[0]


def test_stamp_api_content_sidecar_composes_onto_preflight_todo_sidecar():
    store = TodoStore()
    store.write([{"id": "1", "content": "ship feature", "status": "in_progress"}])
    agent = SimpleNamespace(
        _todo_store=store,
        _repair_message_sequence=lambda _r: None,
        _session_db=None,
        session_id="s-compose",
    )
    rows = [{"role": "user", "content": "proceed", "display_metadata": {"author": {"kind": "human"}}}]
    _fold_todo_snapshot(agent, rows)
    assert rows[0]["content"] == "proceed"
    assert TODO_INJECTION_HEADER in rows[0]["api_content"]

    _stamp_api_content_sidecar(
        agent,
        rows,
        0,
        ext_prefetch_cache="recalled fact",
        plugin_user_context="",
        preflight_compressed=True,
    )
    assert rows[0]["content"] == "proceed"
    assert TODO_INJECTION_HEADER in rows[0]["api_content"]
    assert "recalled fact" in rows[0]["api_content"]
    assert rows[0]["display_metadata"] == {"author": {"kind": "human"}}


# ── Person-authored API-admitted turn (#156802) vs machinery notices ────────


def test_person_authored_admitted_turn_vs_machinery_and_compaction_protection():
    local_source = SimpleNamespace(platform=Platform.LOCAL, is_bot=False)
    discord_source = SimpleNamespace(platform=Platform.DISCORD, is_bot=False)

    # 1. Person-authored canonical local admission (viewer_turn bound) stamps human author.
    exec_tok = executing_admission.set(True)
    viewer_tok = viewer_turn.set(object())
    try:
        viewer_event = SimpleNamespace(internal=False, metadata={}, source=local_source, message_id="adm-viewer-1")
        viewer_meta = persisted_user_metadata_for_event(viewer_event)
        assert viewer_meta["author"] == {"kind": "human"}
    finally:
        viewer_turn.reset(viewer_tok)
        executing_admission.reset(exec_tok)

    # 2. Non-human admissions never receive human author: hosted room, API server, webhook, bot, internal.
    exec_tok = executing_admission.set(True)
    viewer_tok = viewer_turn.set(None)
    try:
        hosted_event = SimpleNamespace(internal=False, metadata={}, source=local_source, message_id="adm-hosted-1")
        with submission_turn_scope("adm-hosted-1", "hosted:room-1:turn-1"):
            assert "author" not in persisted_user_metadata_for_event(hosted_event)
    finally:
        viewer_turn.reset(viewer_tok)
        executing_admission.reset(exec_tok)

    for non_human_event in (
        SimpleNamespace(internal=False, metadata={}, source=SimpleNamespace(platform=Platform.API_SERVER, is_bot=False), message_id="api-1"),
        SimpleNamespace(internal=False, metadata={}, source=SimpleNamespace(platform=Platform.WEBHOOK, is_bot=False), message_id="wh-1"),
        SimpleNamespace(internal=False, metadata={}, source=SimpleNamespace(platform=Platform.DISCORD, is_bot=True), message_id="bot-1"),
        SimpleNamespace(internal=True, metadata={}, source=discord_source, message_id="int-1"),
        SimpleNamespace(internal=False, metadata={}, source=discord_source, message_id="hb-1", _heartbeat_session_id="s-1"),
    ):
        assert "author" not in persisted_user_metadata_for_event(non_human_event)

    bot_tok = admission_author.set({"id": "peer-bot", "kind": "bot", "is_bot": True})
    try:
        assert "author" not in persisted_user_metadata_for_event(
            SimpleNamespace(internal=False, metadata={}, source=discord_source, message_id="d-1")
        )
    finally:
        admission_author.reset(bot_tok)

    # 3. Person-authored turn quoting a machinery/continuation string is distinguished from
    #    unauthored machinery and protected across display projection and compaction.
    human_quote_cont = {
        "role": "user",
        "content": COMPRESSION_CONTINUATION_USER_CONTENT,
        "display_metadata": viewer_meta,
    }
    synthetic_cont = {"role": "user", "content": COMPRESSION_CONTINUATION_USER_CONTENT}

    assert is_trusted_human_user_row(human_quote_cont) is True
    assert is_compression_continuation_marker(human_quote_cont) is False
    assert is_compression_continuation_marker(synthetic_cont) is True
    assert project_compaction_message_for_display(human_quote_cont) is not None
    assert project_compaction_message_for_display(synthetic_cont) is None
    assert _is_real_user_message(human_quote_cont) is True
    assert _is_real_user_message(synthetic_cont) is False

    human_quote_bg = {
        "role": "user",
        "content": "[IMPORTANT: Background process build-1 exited] why did it say that?",
        "display_metadata": viewer_meta,
    }
    machinery_bg = {
        "role": "user",
        "content": "[IMPORTANT: Background process build-1 exited]",
    }
    assert _is_real_user_message(human_quote_bg) is True
    assert _is_real_user_message(machinery_bg) is False

    # Compaction todo fold keeps the human-authored turn's content clean and puts todos in api_content.
    store = TodoStore()
    store.write([{"id": "1", "content": "verify fix", "status": "in_progress"}])
    agent = SimpleNamespace(_todo_store=store, _repair_message_sequence=lambda _r: None)
    compressed = [human_quote_bg]
    _fold_todo_snapshot(agent, compressed)
    assert len(compressed) == 1
    assert compressed[0]["content"] == "[IMPORTANT: Background process build-1 exited] why did it say that?"
    assert TODO_INJECTION_HEADER in compressed[0]["api_content"]
    assert compressed[0]["display_metadata"] == viewer_meta
