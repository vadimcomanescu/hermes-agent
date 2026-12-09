import base64
import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from agent.memory_manager import _without_provider_invisible_display_data
from hermes_cli.gateway_chat_commands import GatewayClientError, _rewind_to
from hermes_cli.web_routers.files import _is_host_file
from hermes_cli.web_routers.sessions import _project_for_display
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope
from session_rules.user_rows import (
    append_injection_to_twin,
    decode_api_parts,
    durable_user_row,
    normalize_user_row_in_place,
)
from session_rules.user_view import render_user_turn_for_display, user_turn_view

PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aK1cAAAAASUVORK5CYII="
)
PNG_DATA_URL = f"data:image/png;base64,{base64.b64encode(PNG_BYTES).decode('ascii')}"


def _write_native_image(home: Path, name: str = "shot.png") -> tuple[Path, str]:
    digest = hashlib.sha256(PNG_BYTES).hexdigest()
    target = home / "cache" / "documents" / "native-inputs" / digest / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(PNG_BYTES)
    return target, digest


def test_split_plane_codec_keeps_content_clean_and_self_validates_twin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    img_path, digest = _write_native_image(tmp_path)
    wire = [
        {"type": "text", "text": f"Check this chart\n\n[Image attached at: {img_path}]"},
        {"type": "image_url", "image_url": {"url": PNG_DATA_URL}},
    ]
    clean, api_content, api_parts, meta = durable_user_row({"role": "user", "content": wire})
    assert clean == "Check this chart"
    assert "data:image/" not in (api_content or "")
    assert "data:image/" not in (api_parts or "")
    assert meta and meta["attachments"][0]["sha256"] == digest

    msg = {"role": "user", "content": clean, "api_content": api_content, "api_parts": api_parts, "display_metadata": meta}
    aug_api, aug_parts = append_injection_to_twin(msg, "<memory-context>\nRECALLED\n</memory-context>")
    assert "RECALLED" in (aug_api or "")
    assert decode_api_parts(aug_parts, aug_api) is not None
    assert decode_api_parts(aug_parts, (aug_api or "") + "\nN-1 writer edit") is None


def test_legacy_mixed_list_and_corrupted_native_file_display_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    img_path, _ = _write_native_image(tmp_path, "legacy.png")
    legacy_row = {
        "role": "user",
        "content": [
            {"type": "text", "text": f"Read invoice\n\n[Image attached at: {img_path}]"},
            {"type": "image_url", "image_url": {"url": PNG_DATA_URL}},
            {"type": "text", "text": "<memory-context>\nPRIVATE_MEMORY\n</memory-context>"},
        ],
    }
    projected = _project_for_display([legacy_row], home=tmp_path, inline_images=False)
    assert projected[0]["content"] == f"Read invoice\n\n@image:{img_path}"
    assert "PRIVATE_MEMORY" not in projected[0]["content"]

    img_path.write_bytes(b"corrupted")
    rendered = render_user_turn_for_display(user_turn_view(legacy_row), inline_images=True, home=tmp_path)
    assert PNG_DATA_URL in rendered
    assert str(img_path) not in rendered


def test_host_file_gates_native_inputs_to_read_only_verified_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    img_path, _ = _write_native_image(tmp_path, "verified.png")
    assert _is_host_file(str(img_path), None, allow_native_inputs=True) is True
    assert _is_host_file(str(img_path), None, allow_native_inputs=False) is False

    img_path.write_bytes(b"tampered")
    assert _is_host_file(str(img_path), None, allow_native_inputs=True) is False


def test_search_memory_egress_gateway_retry_and_stale_hint_materialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    pad = " filler" * 80
    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        store.sessions.create(NewSession(session_id="s-search", source="local", model="test-model"))
        store.messages.append(
            "s-search",
            NewMessage(
                role="user",
                content=f"Review unpaid invoices\n<memory-context>\n{pad} paid HIDDEN_SECRET {pad}\n</memory-context>",
            ),
        )
        assert list(store.search.search_messages("HIDDEN_SECRET", limit=10)) == []
        assert list(store.search.search_messages("paid", limit=10)) == []
        hits = list(store.search.search_messages("unpaid", limit=10))
        assert len(hits) == 1 and "HIDDEN_SECRET" not in hits[0].snippet

    egress = _without_provider_invisible_display_data(
        [
            {
                "role": "user",
                "content": "[prompt withheld]",
                "display_metadata": {"withheld_prompt": "VETOED_PROMPT", "typed_ask": "raw ask"},
                "api_content": "secret",
                "api_parts": "{}",
                "_turn_input": [{"type": "image_url", "image_url": {"url": PNG_DATA_URL}}],
            }
        ]
    )
    dumped = json.dumps(egress)
    assert "VETOED_PROMPT" not in dumped and "typed_ask" not in dumped and "api_parts" not in dumped

    stale = str(tmp_path / "swept" / "receipt.png")
    row = {
        "role": "user",
        "content": [
            {"type": "text", "text": f'Check receipt\n@image:"{stale}"'},
            {"type": "image_url", "image_url": {"url": PNG_DATA_URL}},
        ],
    }
    assert normalize_user_row_in_place(row, materialize_missing=True) is True
    twin = decode_api_parts(row.get("api_parts"), row.get("api_content"))
    assert twin is not None
    refs = [p for p in twin["parts"] if p.get("type") == "image_ref"]
    assert len(refs) == 1 and refs[0]["path"] != stale and Path(refs[0]["path"]).is_file()

    snapshot = {
        "messages": [
            {"row_id": 1, "role": "user", "content": "Caption", "display_metadata": {"attachments": [{"kind": "image", "path": refs[0]["path"]}]}}
        ]
    }
    with pytest.raises(GatewayClientError):
        _rewind_to(1, retry=True)(snapshot)


def test_pre_api_parts_db_upgrade_and_n1_writer_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    img_path, _ = _write_native_image(tmp_path, "upgrade.png")
    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        store.sessions.create(NewSession(session_id="s-up", source="local", model="test-model"))

    with sqlite3.connect(tmp_path / "state.db") as conn:
        conn.execute("DROP TRIGGER IF EXISTS messages_api_parts_revision_update")
        conn.execute("ALTER TABLE messages DROP COLUMN api_parts")
        conn.execute("INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
                     ("s-up", "user", "Legacy\n<memory-context>\nOLD\n</memory-context>", 1.0))
        conn.commit()

    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        wire = [{"type": "text", "text": f"New\n\n[Image attached at: {img_path}]"}, {"type": "image_url", "image_url": {"url": PNG_DATA_URL}}]
        clean, api_c, api_p, meta = durable_user_row({"role": "user", "content": wire})
        new_id = store.messages.append("s-up", NewMessage(role="user", content=clean, api_content=api_c, api_parts=api_p, display_metadata=meta))

    with sqlite3.connect(tmp_path / "state.db") as conn:
        rev_before = conn.execute("SELECT transcript_revision FROM sessions WHERE id='s-up'").fetchone()[0]
        conn.execute("UPDATE messages SET api_content = ? WHERE id = ?", (api_c + "\nN-1 edit", new_id))
        conn.commit()
        rev_after = conn.execute("SELECT transcript_revision FROM sessions WHERE id='s-up'").fetchone()[0]
        assert rev_after > rev_before

    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        rows = [m.as_openai_message() for m in store.messages.read_conversation("s-up")]
        assert decode_api_parts(rows[1].get("api_parts"), rows[1].get("api_content")) is None
        projected = _project_for_display(rows, home=tmp_path, inline_images=False)
        assert "OLD" not in projected[0]["content"]
        assert projected[1]["content"] == f"New\n@image:{img_path}"
