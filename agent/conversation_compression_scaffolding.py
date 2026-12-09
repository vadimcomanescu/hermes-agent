"""Which user-role rows are runtime scaffolding rather than something the person typed.

Also the todo-snapshot block compaction folds into the trailing user row: it runs from
``TODO_INJECTION_HEADER`` to a line holding only ``TODO_INJECTION_FOOTER``. The footer lets a strip keep
user text that came after the block: the pre-call repair (``_merge_consecutive_users``) can join the next
user turn onto a row that already carries a snapshot, and todo content may itself hold blank lines, so
nothing else marks where the block ends (#137652).
"""

from __future__ import annotations

import re
from typing import Any

from agent.message_metadata import MERGED_TURN_PREFIX
from tools.todo_tool import TODO_INJECTION_FOOTER, TODO_INJECTION_HEADER

_SYNTHETIC_USER_PREFIXES = (
    "[System: Your previous response was truncated", "[System: The previous response was cut off",
    "[System: Your previous tool call", "[Your active task list was preserved across context compression]",
    "[IMPORTANT: Background process ",
)


def _message_text(message: Any) -> str:
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text") or part.get("content") or "") for part in content if isinstance(part, dict)
        )
    return ""


_SYNTHETIC_USER_FLAGS = (
    "_todo_snapshot_synthetic", "_empty_recovery_synthetic", "_verification_stop_synthetic", "_pre_verify_synthetic",
    "_dropped_toolcall_nudge",
)


def has_scaffolding_flag(message: dict) -> bool:
    """A runtime user-role row stamped by its producer (nudges, task-list snapshots)."""
    return any(message.get(f) for f in _SYNTHETIC_USER_FLAGS)


def is_user_role_scaffolding(message: dict) -> bool:
    """A runtime row in the user role, by flag or opening text (nudges, task-list snapshots, single background-process completion and watch-match notices)."""
    if has_scaffolding_flag(message):
        return True
    from session_rules.turns import is_trusted_human_user_row
    if is_trusted_human_user_row(message):
        return False
    return _message_text(message).strip().startswith(_SYNTHETIC_USER_PREFIXES)


# A footer closes the block only on a line of its own, and ``close_todo_snapshot`` indents any such
# line inside the block (multiline task text is rendered verbatim), so the first match is the real end.
_TODO_FOOTER_LINE = re.compile(rf"^{re.escape(TODO_INJECTION_FOOTER)}$", re.MULTILINE)
# What the fold (before the block) and ``_merge_consecutive_users`` (after it) put between texts.
_TEXT_JOIN = "\n\n"


def close_todo_snapshot(snapshot: str) -> str:
    """*snapshot* (header, tasks, optional skill-reload notice) with its closing footer line."""
    body = _TODO_FOOTER_LINE.sub(lambda match: f"  {match.group(0)}", snapshot)
    return f"{body}\n{TODO_INJECTION_FOOTER}"


def _join_kept_text(head: str, tail: str) -> str:
    """Rejoin the user text around a removed block; each side loses only the separator, never its own
    whitespace (an indented code follow-up keeps its indent)."""
    head, tail = head.removesuffix(_TEXT_JOIN), tail.removeprefix(_TEXT_JOIN)
    return f"{head}{_TEXT_JOIN}{tail}" if head and tail else head or tail


def _strip_snapshot_text(text: str) -> str:
    """*text* without its first snapshot block. A block with no footer (written before the footer
    existed) ends the text, as it always did."""
    start = text.find(TODO_INJECTION_HEADER)
    if start == -1:
        return text
    end = _TODO_FOOTER_LINE.search(text, start)
    if end is None:
        return text[:start].rstrip()
    return _join_kept_text(text[:start], text[end.end():])


def _strip_stale_todo_snapshot(content: Any) -> Any:
    """Remove a previously merged todo-snapshot block from message content.
    A surviving block is stale; stripping before re-injection prevents accumulation across boundaries,
    and any user text merged after the block stays."""
    if isinstance(content, str):
        return _strip_snapshot_text(content)
    if isinstance(content, list):
        cleaned = []
        for part in content:
            text = str(part.get("text") or "") if isinstance(part, dict) and part.get("type") == "text" else ""
            if TODO_INJECTION_HEADER not in text:
                cleaned.append(part)
            elif stripped := _strip_snapshot_text(text):
                cleaned.append({**part, "text": stripped})
        return cleaned
    return content


def _strip_stale_todo_snapshot_from_row(message: dict) -> Any:
    """``message`` content without its stale snapshot block, keeping user text merged after it.

    A block folded before the footer existed has no end marker, but when the consecutive-user repair
    merged a turn after it, ``MERGED_TURN_PREFIX`` records exactly where the merged text starts.
    """
    content, prefix = message.get("content"), message.get(MERGED_TURN_PREFIX)
    if (
        isinstance(content, str) and isinstance(prefix, str) and content.startswith(prefix)
        and TODO_INJECTION_HEADER in prefix and not _TODO_FOOTER_LINE.search(prefix)
    ):
        return _join_kept_text(_strip_snapshot_text(prefix), content[len(prefix):])
    return _strip_stale_todo_snapshot(content)


def strip_stale_todo_snapshot_from_merge_prefix(message: dict) -> None:
    """Strip the stale block from the row's recorded pre-merge content too, so the durable
    current-turn override keeps the earlier unanswered user turn."""
    if isinstance(prefix := message.get(MERGED_TURN_PREFIX), str):
        message[MERGED_TURN_PREFIX] = _strip_stale_todo_snapshot(prefix)


def _todo_snapshot_is_only_content(content: Any, stripped: Any) -> bool:
    """Return whether stripping the snapshot leaves no structured content.
    Text snapshots trail a string; structured ones occupy their own text part, so only an empty remainder
    proves the row was scaffolding alone. Text extraction is deliberately not used: image, audio and other
    non-text parts must survive."""
    if isinstance(content, str) and isinstance(stripped, str):
        return not stripped.strip()
    if isinstance(content, list) and isinstance(stripped, list):
        return not stripped
    return False


def strip_stale_todo_snapshot_from_api(message: dict) -> Any:
    """Strip a stale todo snapshot from ``message['api_content']`` without dropping follow-ups on footerless legacy merges."""
    api_content = message.get("api_content")
    if not isinstance(api_content, str):
        return api_content
    start = api_content.find(TODO_INJECTION_HEADER)
    if start == -1:
        return api_content
    if _TODO_FOOTER_LINE.search(api_content, start) is not None:
        return _strip_stale_todo_snapshot(api_content)
    prefix = message.get(MERGED_TURN_PREFIX)
    if isinstance(prefix, str) and prefix:
        prefix_pos = api_content.find(prefix)
        if prefix_pos != -1 and start < prefix_pos + len(prefix):
            return _join_kept_text(
                _strip_snapshot_text(api_content[:prefix_pos + len(prefix)]),
                api_content[prefix_pos + len(prefix):],
            )
        content = message.get("content")
        if isinstance(content, str) and content.startswith(prefix):
            tail_suffix = content[len(prefix):]
            if tail_suffix:
                tail_pos = api_content.find(tail_suffix, start)
                if tail_pos != -1:
                    return _join_kept_text(api_content[:start], api_content[tail_pos:])
        return None
    return _strip_stale_todo_snapshot(api_content)


def _strip_author_for_embedded_scaffolding(message: dict) -> None:
    """Drop ``display_metadata.author`` when runtime scaffolding falls back to embedding into ``content``."""
    meta = message.get("display_metadata")
    if isinstance(meta, dict) and "author" in meta:
        filtered = {k: v for k, v in meta.items() if k != "author"}
        if filtered:
            message["display_metadata"] = filtered
        else:
            message.pop("display_metadata", None)


def strip_stale_todo_from_compressed(agent: Any, compressed: list, *, replace_content) -> None:
    """Remove the newest stale todo snapshot from ``compressed`` (both ``content`` and ``api_content``)."""
    for idx in range(len(compressed) - 1, -1, -1):
        msg = compressed[idx]
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        content = msg.get("content")
        stripped = _strip_stale_todo_snapshot_from_row(msg)
        api = msg.get("api_content")
        api_stripped = strip_stale_todo_snapshot_from_api(msg) if isinstance(api, str) else api
        content_changed = stripped != content
        api_changed = isinstance(api, str) and api_stripped != api
        if not content_changed and not api_changed:
            continue
        if content_changed and msg.get("_todo_snapshot_synthetic") and _todo_snapshot_is_only_content(content, stripped):
            compressed.pop(idx)
            if idx < len(compressed):
                agent._repair_message_sequence(compressed)
        else:
            if content_changed:
                strip_stale_todo_snapshot_from_merge_prefix(msg)
                replace_content(msg, stripped)
                msg.pop("_todo_snapshot_synthetic", None)
            if api_changed:
                if isinstance(api_stripped, str) and api_stripped and api_stripped != msg.get("content"):
                    msg["api_content"] = api_stripped
                else:
                    msg.pop("api_content", None)
        break


def fold_live_todo_into_tail(
    agent: Any, compressed: list, todo_snapshot: str, *, is_real_user, replace_content,
) -> None:
    """Fold *todo_snapshot* into a trailing real user row's ``api_content`` sidecar when supported,
    falling back to ``content`` (or a standalone synthetic row) otherwise."""
    use_api_sidecar = (
        not bool(
            getattr(agent, "_moa_active", False)
            or getattr(agent, "provider", None) == "moa"
            or getattr(agent, "moa_config", None)
        )
        and getattr(agent, "api_mode", None) != "codex_app_server"
    )
    from agent.context_compressor import _append_text_to_content
    merged = False
    tail = compressed[-1] if compressed and isinstance(compressed[-1], dict) else None
    if tail is not None and tail.get("role") == "user":
        orig_content = tail.get("content")
        stripped = _strip_stale_todo_snapshot_from_row(tail)
        probe = {key: value for key, value in tail.items() if key != "content"}
        probe["content"] = stripped
        if is_real_user(probe):
            if use_api_sidecar and isinstance(stripped, str):
                existing_api = tail.get("api_content")
                content_rewritten = stripped != orig_content
                keep_existing_api = (
                    isinstance(existing_api, str) and bool(existing_api)
                    and (not content_rewritten or TODO_INJECTION_HEADER in existing_api)
                )
                base_api = strip_stale_todo_snapshot_from_api(tail) if keep_existing_api else stripped
                if not isinstance(base_api, str) or not base_api:
                    base_api = stripped
                if content_rewritten:
                    strip_stale_todo_snapshot_from_merge_prefix(tail)
                    replace_content(tail, stripped)
                tail["api_content"] = f"{base_api}\n\n{todo_snapshot}" if base_api else todo_snapshot
            else:
                snapshot_text = f"\n\n{todo_snapshot}" if isinstance(stripped, str) and stripped else todo_snapshot
                replace_content(tail, _append_text_to_content(stripped, snapshot_text))
                _strip_author_for_embedded_scaffolding(tail)
            merged = True
        elif stripped != orig_content and not _message_text({"role": "user", "content": stripped}).strip():
            replace_content(tail, todo_snapshot)
            tail["_todo_snapshot_synthetic"] = True
            merged = True
    if not merged:
        compressed.append({"role": "user", "content": todo_snapshot, "_todo_snapshot_synthetic": True})
