"""Server-only transcript authorship provenance and sidecar merge helpers.

Pure rules shared across session imports, storage portability, alternation repair,
and compaction. Standard library only.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any, Optional


def row_author(message: Mapping[str, Any]) -> Any:
    """Return the server-stamped ``display_metadata["author"]`` value, or ``None``."""
    meta = message.get("display_metadata")
    return meta.get("author") if isinstance(meta, Mapping) else None


def is_trusted_human_user_row(message: Mapping[str, Any]) -> bool:
    """True when server-stamped ``display_metadata.author`` proves a human user row without a typed ``display_kind``."""
    if not isinstance(message, Mapping) or message.get("display_kind"):
        return False
    author = row_author(message)
    return isinstance(author, Mapping) and author.get("kind") == "human"


def strip_untrusted_author(
    clean_message: dict[str, Any],
    load_json: Callable[[str, str], Any],
    message_path: str,
) -> None:
    """Strip client-supplied ``display_metadata.author`` so external imports cannot forge provenance."""
    raw_display_metadata = clean_message.get("display_metadata")
    if isinstance(raw_display_metadata, dict):
        if "author" not in raw_display_metadata:
            return
        filtered_meta = {k: v for k, v in raw_display_metadata.items() if k != "author"}
        if filtered_meta:
            clean_message["display_metadata"] = filtered_meta
        else:
            clean_message.pop("display_metadata", None)
    elif isinstance(raw_display_metadata, str):
        try:
            parsed_meta = load_json(raw_display_metadata, f"{message_path}.display_metadata")
        except json.JSONDecodeError:
            parsed_meta = None
        if isinstance(parsed_meta, dict) and "author" in parsed_meta:
            filtered_meta = {k: v for k, v in parsed_meta.items() if k != "author"}
            if filtered_meta:
                clean_message["display_metadata"] = json.dumps(filtered_meta)
            else:
                clean_message.pop("display_metadata", None)


def merge_user_sidecars_with(
    prev: dict[str, Any],
    msg: Mapping[str, Any],
    *,
    drop_stale: Callable[[dict[str, Any]], None],
    merged_content: Optional[str] = None,
) -> bool:
    """Merge ``api_content`` sidecars and reconcile ``display_metadata.author`` when *msg* folds into *prev*."""
    prev_content = prev.get("content", "")
    new_content = msg.get("content", "")
    prev_api_raw, msg_api_raw = prev.get("api_content"), msg.get("api_content")
    had_api_sidecar = "api_content" in prev
    has_merged_api = (
        (isinstance(prev_api_raw, str) and bool(prev_api_raw))
        or (isinstance(msg_api_raw, str) and bool(msg_api_raw))
    )
    if has_merged_api:
        prev_api = prev_api_raw if isinstance(prev_api_raw, str) and prev_api_raw else prev_content
        msg_api = msg_api_raw if isinstance(msg_api_raw, str) and msg_api_raw else new_content
        merged_api = "\n\n".join(c for c in (prev_api, msg_api) if isinstance(c, str) and c)
    else:
        merged_api = None
    final_content = (
        merged_content
        if merged_content is not None
        else "\n\n".join(c for c in (prev_content, new_content) if isinstance(c, str) and c)
    )
    prev["content"] = final_content
    drop_stale(prev)
    if merged_api and merged_api != final_content:
        prev["api_content"] = merged_api
    prev_meta = prev.get("display_metadata")
    prev_author = row_author(prev)
    msg_author = row_author(msg)
    author_stripped = False
    if isinstance(prev_meta, dict) and "author" in prev_meta and prev_author != msg_author:
        filtered_meta = {k: v for k, v in prev_meta.items() if k != "author"}
        if filtered_meta:
            prev["display_metadata"] = filtered_meta
        else:
            prev.pop("display_metadata", None)
        author_stripped = True
    return had_api_sidecar or bool(prev.get("api_content")) or author_stripped
