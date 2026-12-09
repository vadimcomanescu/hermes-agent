
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, MutableMapping
from pathlib import Path
from typing import Any, NamedTuple, Optional


class NativeInputRef(NamedTuple):
    sha256: str
    name: str
    rel_ref: str


class DurableUserRow(NamedTuple):
    content: Any
    api_content: Optional[str]
    api_parts: Optional[str]
    display_metadata: Optional[dict[str, Any]]

from session_rules.turns import (
    _IMAGE_PART_TYPES,
    _durable_content,
    _image_marker,
    is_compaction_summary_message,
    sanitize_context,
    split_user_originated_turn,
)

API_PARTS_VERSION = 1
ATTACHMENTS_METADATA_KEY = "attachments"
TURN_INPUT_FIELD = "_turn_input"
MODEL_ONLY_SIDECAR_FIELDS = ("api_content", "api_parts", TURN_INPUT_FIELD)

_DEFAULT_IMAGE_CAPTION = "What do you see in this image?"
_IMAGE_ATTACHED_HINT_RE = re.compile(r"^\[Image attached(?P<local> at)?: (?P<ref>.+)\]$")
_IMAGE_DIRECTIVE_RE = re.compile(r"^@image:(?P<ref>`[^`\n]+`|\"[^\"\n]+\"|'[^'\n]+'|\S+)$")
_SCREENSHOT_MARKER_RE = re.compile(r"^\[screenshot(?: detail=(?P<detail>low|high|auto))?\]$")
_NATIVE_INPUT_TAIL_RE = re.compile(r"(?:^|[\\/])native-inputs[\\/](?P<sha>[0-9a-f]{64})[\\/](?P<name>[^\\/]+)$")
_DATA_IMAGE_HEADER_RE = re.compile(r"^data:(?P<mime>image/[\w.+-]+);base64,", re.IGNORECASE)
_REMOTE_URL_RE = re.compile(r"^https?://", re.IGNORECASE)

_MODEL_ONLY_FENCES: set[str] = {"memory-context"}
_MODEL_ONLY_NOTE_PREFIXES = (
    "[System note:",
    "[Gateway note:",
    "[Surface switch:",
    "[Skills index:",
)


def register_model_only_fence(tag: str) -> None:
    cleaned = (tag or "").strip().lower()
    if cleaned and re.fullmatch(r"[a-z][a-z0-9_-]*", cleaned):
        _MODEL_ONLY_FENCES.add(cleaned)


def model_only_fences() -> frozenset[str]:
    return frozenset(_MODEL_ONLY_FENCES)


def strip_registered_model_only_fences(text: str) -> str:
    if not text:
        return ""
    cleaned = sanitize_context(text)
    for tag in sorted(_MODEL_ONLY_FENCES):
        if tag == "memory-context":
            continue
        escaped = re.escape(tag)
        cleaned = re.sub(rf"<\s*{escaped}\s*>[\s\S]*?</\s*{escaped}\s*>", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(rf"</?\s*{escaped}\s*>", "", cleaned, flags=re.IGNORECASE)
    return cleaned


def is_model_only_text_block(text: str) -> bool:
    stripped = (text or "").lstrip()
    if not stripped:
        return False
    if any(stripped.startswith(prefix) for prefix in _MODEL_ONLY_NOTE_PREFIXES):
        return True
    lowered = stripped.lower()
    for tag in _MODEL_ONLY_FENCES:
        if lowered.startswith(f"<{tag}>") or lowered.startswith(f"<{tag} "):
            return True
    return False


def unquote_directive_ref(raw: str) -> str:
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("`", '"', "'"):
        return raw[1:-1]
    return raw


def format_image_directive_value(path: str) -> str:
    if not path:
        return ""
    if any(ch.isspace() for ch in path):
        if "`" not in path:
            return f"`{path}`"
        if '"' not in path:
            return f'"{path}"'
        return f"'{path}'"
    return path


def extract_native_input_ref(path: str) -> Optional[NativeInputRef]:
    if not isinstance(path, str) or not path or ".." in Path(path).parts:
        return None
    match = _NATIVE_INPUT_TAIL_RE.search(path.strip())
    if not match:
        return None
    sha = match.group("sha")
    name = match.group("name")
    if not name or name in (".", ".."):
        return None
    return NativeInputRef(sha256=sha, name=name, rel_ref=f"{sha}/{name}")


def api_content_digest(api_content: Optional[str]) -> Optional[str]:
    if not isinstance(api_content, str) or not api_content:
        return None
    return hashlib.sha256(api_content.encode("utf-8", errors="surrogatepass")).hexdigest()


def _extract_image_url_and_detail(part: Mapping[str, Any]) -> tuple[str, Optional[str], Optional[str]]:
    ptype = part.get("type")
    if ptype == "image":
        source = part.get("source")
        if isinstance(source, Mapping) and source.get("type") == "base64":
            data = source.get("data")
            mime = str(source.get("media_type") or "image/png").strip()
            if isinstance(data, str) and data:
                return f"data:{mime};base64,{data}", part.get("detail"), mime
        return "", None, None
    raw = part.get("image_url")
    detail = part.get("detail")
    url = ""
    if isinstance(raw, Mapping):
        if isinstance(raw.get("url"), str):
            url = raw["url"]
        if detail is None and isinstance(raw.get("detail"), str):
            detail = raw["detail"]
    elif isinstance(raw, str):
        url = raw
    mime = None
    if url:
        m = _DATA_IMAGE_HEADER_RE.match(url)
        if m:
            mime = m.group("mime").lower()
    return url, detail if detail in ("low", "high", "auto") else None, mime


def _collect_local_hints_from_parts(parts: list[Any]) -> list[str]:
    hints: list[str] = []
    for part in parts:
        if not isinstance(part, Mapping) or part.get("type") != "text":
            continue
        text = part.get("text")
        if not isinstance(text, str):
            continue
        for line in text.splitlines():
            stripped = line.strip()
            m_hint = _IMAGE_ATTACHED_HINT_RE.fullmatch(stripped)
            if m_hint and m_hint.group("local"):
                hints.append(m_hint.group("ref").strip())
                continue
            m_dir = _IMAGE_DIRECTIVE_RE.fullmatch(stripped)
            if m_dir:
                ref = unquote_directive_ref(m_dir.group("ref"))
                if not _REMOTE_URL_RE.match(ref):
                    hints.append(ref)
    return hints


def dehydrate_image_part(
    part: Mapping[str, Any],
    *,
    local_path: Optional[str] = None,
    attachment_meta: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    if part.get("type") == "image_ref":
        return dict(part)
    url, detail, mime = _extract_image_url_and_detail(part)
    if url and _REMOTE_URL_RE.match(url):
        payload: dict[str, Any] = {"url": url}
        if detail:
            payload["detail"] = detail
        return {"type": "image_url", "image_url": payload}

    candidate_path = local_path
    if not candidate_path and isinstance(attachment_meta, Mapping):
        candidate_path = attachment_meta.get("path") or attachment_meta.get("ref")
    if isinstance(candidate_path, str) and candidate_path:
        native = extract_native_input_ref(candidate_path)
        entry: dict[str, Any] = {
            "type": "image_ref",
            "ref": native.rel_ref if native else candidate_path,
            "path": candidate_path,
            "sha256": native.sha256 if native else (attachment_meta.get("sha256") if isinstance(attachment_meta, Mapping) else None),
            "mime": mime or (attachment_meta.get("mime") if isinstance(attachment_meta, Mapping) else None),
        }
        if detail:
            entry["detail"] = detail
        if isinstance(attachment_meta, Mapping):
            if attachment_meta.get("wire_ref"):
                entry["wire_ref"] = attachment_meta["wire_ref"]
            if attachment_meta.get("wire_path"):
                entry["wire_path"] = attachment_meta["wire_path"]
        return entry

    entry: dict[str, Any] = {
        "type": "image_ref",
        "ephemeral": True,
    }
    if detail:
        entry["detail"] = detail
    if mime:
        entry["mime"] = mime
    return entry


def encode_api_parts(
    parts: list[dict[str, Any]],
    api_content: Optional[str],
    *,
    input_len: Optional[int] = None,
    attachments: Optional[list[dict[str, Any]]] = None,
) -> Optional[str]:
    digest = api_content_digest(api_content)
    if not digest or not isinstance(parts, list) or not parts:
        return None
    local_hints = _collect_local_hints_from_parts(parts)
    hint_idx = 0
    att_idx = 0
    att_list = attachments if isinstance(attachments, list) else []
    encoded_parts: list[dict[str, Any]] = []
    for part in parts:
        if not isinstance(part, Mapping) or not isinstance(ptype := part.get("type"), str):
            continue
        if ptype == "image_ref":
            encoded_parts.append(dict(part))
            att_idx += 1
        elif ptype in _IMAGE_PART_TYPES:
            url, _, _ = _extract_image_url_and_detail(part)
            att_meta = att_list[att_idx] if att_idx < len(att_list) else None
            att_idx += 1
            if url and _REMOTE_URL_RE.match(url):
                encoded_parts.append(dehydrate_image_part(part, attachment_meta=att_meta))
            else:
                local_path = local_hints[hint_idx] if hint_idx < len(local_hints) else None
                hint_idx += 1
                encoded_parts.append(dehydrate_image_part(part, local_path=local_path, attachment_meta=att_meta))
        elif ptype == "text":
            encoded_parts.append({"type": "text", "text": str(part.get("text") or "")})
        else:
            encoded_parts.append(dict(part))
    if not encoded_parts:
        return None
    payload = {
        "v": API_PARTS_VERSION,
        "of": digest,
        "input_len": len(encoded_parts) if input_len is None else int(input_len),
        "parts": encoded_parts,
    }
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)


def decode_api_parts(raw: Any, api_content: Optional[str]) -> Optional[dict[str, Any]]:
    expected_digest = api_content_digest(api_content)
    if not expected_digest or not isinstance(raw, str) or not raw:
        return None
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return None
    if not isinstance(parsed, dict):
        return None
    if parsed.get("v") != API_PARTS_VERSION:
        return None
    if parsed.get("of") != expected_digest:
        return None
    parts = parsed.get("parts")
    if not isinstance(parts, list) or not parts:
        return None
    return parsed


def has_valid_api_parts(msg: Mapping[str, Any]) -> bool:
    return decode_api_parts(msg.get("api_parts"), msg.get("api_content")) is not None


def twin_image_count(msg: Mapping[str, Any]) -> int:
    twin = decode_api_parts(msg.get("api_parts"), msg.get("api_content"))
    if twin is None:
        return 0
    has_live_input = isinstance(msg.get("_turn_input"), list)
    return sum(
        1
        for part in twin["parts"]
        if isinstance(part, Mapping)
        and (
            (isinstance(t := part.get("type"), str) and t in _IMAGE_PART_TYPES)
            or (part.get("type") == "image_ref" and (has_live_input or not part.get("ephemeral")))
        )
    )


def row_has_media_attachments(msg: Mapping[str, Any]) -> bool:
    if not isinstance(msg, Mapping):
        return False
    meta = msg.get("display_metadata")
    if isinstance(meta, Mapping) and meta.get(ATTACHMENTS_METADATA_KEY):
        return True
    twin = decode_api_parts(msg.get("api_parts"), msg.get("api_content"))
    if twin is not None:
        return any(
            isinstance(part, Mapping) and isinstance(t := part.get("type"), str) and t in (_IMAGE_PART_TYPES | {"image_ref"})
            for part in twin.get("parts") or ()
        )
    return False


def _durable_text_from_twin_parts(parts: list[dict[str, Any]]) -> str:
    chunks: list[str] = []
    for part in parts:
        if not isinstance(part, Mapping) or not isinstance(ptype := part.get("type"), str):
            continue
        if ptype in ("text", "input_text", "output_text"):
            chunks.append(str(part.get("text") or ""))
        elif ptype == "image_ref":
            detail = part.get("detail")
            chunks.append(f"[screenshot detail={detail}]" if detail in ("low", "high", "auto") else "[screenshot]")
        elif ptype in _IMAGE_PART_TYPES:
            chunks.append(_image_marker(dict(part)))
    return "\n".join(chunks)


def _extract_caption_and_attachments_from_text(text: str) -> tuple[str, list[dict[str, Any]]]:
    cleaned = strip_registered_model_only_fences(text)
    kept_lines: list[str] = []
    attachments: list[dict[str, Any]] = []
    for line in cleaned.splitlines():
        stripped = line.strip()
        m_hint = _IMAGE_ATTACHED_HINT_RE.fullmatch(stripped)
        if m_hint:
            ref = m_hint.group("ref").strip()
            native = extract_native_input_ref(ref) if m_hint.group("local") else None
            attachments.append({
                "kind": "image",
                "ref": native.rel_ref if native else ref,
                "path": ref if m_hint.group("local") else None,
                "sha256": native.sha256 if native else None,
                "name": native.name if native else (Path(ref).name if m_hint.group("local") else None),
            })
            continue
        m_dir = _IMAGE_DIRECTIVE_RE.fullmatch(stripped)
        if m_dir:
            ref = unquote_directive_ref(m_dir.group("ref"))
            is_remote = bool(_REMOTE_URL_RE.match(ref))
            native = None if is_remote else extract_native_input_ref(ref)
            attachments.append({
                "kind": "image",
                "ref": native.rel_ref if native else ref,
                "path": None if is_remote else ref,
                "sha256": native.sha256 if native else None,
                "name": native.name if native else (None if is_remote else Path(ref).name),
            })
            continue
        kept_lines.append(line)
    while kept_lines and not kept_lines[-1].strip():
        kept_lines.pop()
    if attachments:
        while kept_lines and _SCREENSHOT_MARKER_RE.fullmatch(kept_lines[-1].strip()):
            kept_lines.pop()
        while kept_lines and not kept_lines[-1].strip():
            kept_lines.pop()
    caption = "\n".join(kept_lines).strip()
    if attachments and caption == _DEFAULT_IMAGE_CAPTION:
        caption = ""
    return caption, attachments


def clean_user_display_content(
    raw_content: Any,
    *,
    override: Any = None,
    existing_attachments: Optional[list[dict[str, Any]]] = None,
) -> tuple[str, list[dict[str, Any]]]:
    source = override if override is not None else raw_content
    attachments: list[dict[str, Any]] = []
    if isinstance(source, str):
        caption, found = _extract_caption_and_attachments_from_text(source)
        attachments.extend(found)
    elif isinstance(source, list):
        last_img_idx = max(
            (
                idx
                for idx, part in enumerate(source)
                if isinstance(part, Mapping) and isinstance(t := part.get("type"), str) and t in (_IMAGE_PART_TYPES | {"image_ref"})
            ),
            default=-1,
        )
        text_chunks: list[str] = []
        image_parts: list[Mapping[str, Any]] = []
        for idx, part in enumerate(source):
            if not isinstance(part, Mapping) or not isinstance(ptype := part.get("type"), str):
                continue
            if ptype in ("text", "input_text", "output_text"):
                raw_text = str(part.get("text") or "")
                if last_img_idx >= 0 and idx > last_img_idx and is_model_only_text_block(raw_text):
                    continue
                c, found = _extract_caption_and_attachments_from_text(raw_text)
                if found:
                    attachments.extend(found)
                if c:
                    text_chunks.append(c)
            elif ptype in (_IMAGE_PART_TYPES | {"image_ref"}):
                image_parts.append(part)
        caption = "\n\n".join(text_chunks).strip()
        if image_parts and not attachments:
            for part in image_parts:
                if part.get("type") == "image_ref":
                    attachments.append({
                        "kind": "image",
                        "ref": part.get("ref"),
                        "path": part.get("path"),
                        "sha256": part.get("sha256"),
                        "mime": part.get("mime"),
                        "detail": part.get("detail"),
                    })
                else:
                    url, detail, mime = _extract_image_url_and_detail(part)
                    if url and _REMOTE_URL_RE.match(url):
                        attachments.append({"kind": "image", "ref": url, "path": None, "sha256": None, "mime": mime, "detail": detail})
                    else:
                        attachments.append({"kind": "image", "ref": None, "path": None, "sha256": None, "mime": mime, "detail": detail})
        elif image_parts and len(attachments) == len(image_parts):
            for att, part in zip(attachments, image_parts):
                if part.get("type") != "image_ref":
                    _, detail, mime = _extract_image_url_and_detail(part)
                    if mime and not att.get("mime"):
                        att["mime"] = mime
                    if detail and not att.get("detail"):
                        att["detail"] = detail
        if caption == _DEFAULT_IMAGE_CAPTION and (attachments or image_parts):
            caption = ""
    else:
        caption = ""

    if not attachments and override is not None and raw_content is not override:
        _, raw_attachments = clean_user_display_content(raw_content)
        attachments.extend(raw_attachments)

    if not attachments and isinstance(existing_attachments, list):
        attachments = [dict(item) for item in existing_attachments if isinstance(item, Mapping)]

    if not caption and attachments:
        caption = "[screenshot]"
    return caption, attachments


def _merge_attachments_metadata(
    display_metadata: Any,
    attachments: list[dict[str, Any]],
) -> Optional[dict[str, Any]]:
    meta = dict(display_metadata) if isinstance(display_metadata, Mapping) else {}
    if attachments:
        meta[ATTACHMENTS_METADATA_KEY] = attachments
        meta.pop("typed_ask", None)
    return meta or None


def durable_user_row(
    msg: Mapping[str, Any],
    *,
    override: Any = None,
    wire_parts: Optional[list[dict[str, Any]]] = None,
) -> DurableUserRow:
    raw_content = msg.get("content")
    existing_api_content = msg.get("api_content") if isinstance(msg.get("api_content"), str) else None
    existing_api_parts = msg.get("api_parts") if isinstance(msg.get("api_parts"), str) else None
    existing_meta = msg.get("display_metadata") if isinstance(msg.get("display_metadata"), Mapping) else None
    existing_attachments = (
        existing_meta.get(ATTACHMENTS_METADATA_KEY)
        if isinstance(existing_meta, Mapping) and isinstance(existing_meta.get(ATTACHMENTS_METADATA_KEY), list)
        else None
    )

    if wire_parts is None and not isinstance(raw_content, list):
        if decode_api_parts(existing_api_parts, existing_api_content) is not None:
            if override is not None:
                clean_text, attachments = clean_user_display_content(
                    override, override=override, existing_attachments=existing_attachments
                )
                return DurableUserRow(
                    clean_text,
                    existing_api_content,
                    existing_api_parts,
                    _merge_attachments_metadata(existing_meta, attachments),
                )
            clean_text = raw_content if isinstance(raw_content, str) else _durable_content(raw_content)
            return DurableUserRow(clean_text, existing_api_content, existing_api_parts, dict(existing_meta) if existing_meta else None)

    effective_wire = wire_parts
    if effective_wire is None and isinstance(raw_content, list):
        effective_wire = raw_content
    elif effective_wire is None and isinstance(msg.get(TURN_INPUT_FIELD), list):
        effective_wire = msg.get(TURN_INPUT_FIELD)

    if effective_wire is None:
        return DurableUserRow(raw_content, existing_api_content, None, dict(existing_meta) if existing_meta else None)

    if is_compaction_summary_message(msg):
        handoff, live = split_user_originated_turn(msg)
        if handoff is not None and live is not None:
            handoff_text = _durable_content(handoff.get("content")) or ""
            live_clean, attachments = clean_user_display_content(
                live.get("content"), override=override, existing_attachments=existing_attachments
            )
            clean_text = f"{handoff_text}\n\n{live_clean}".strip() if live_clean else handoff_text
        else:
            clean_text, attachments = clean_user_display_content(
                effective_wire, override=override, existing_attachments=existing_attachments
            )
    else:
        clean_text, attachments = clean_user_display_content(
            effective_wire, override=override, existing_attachments=existing_attachments
        )

    api_content = existing_api_content or _durable_content(effective_wire)
    if not isinstance(api_content, str) or not api_content:
        api_content = _durable_content(effective_wire)
    api_parts = encode_api_parts(effective_wire, api_content, attachments=attachments)
    display_metadata = _merge_attachments_metadata(existing_meta, attachments)
    return DurableUserRow(clean_text, api_content, api_parts, display_metadata)


def _materialize_missing_inline_images(parts: list[Any]) -> Optional[list[Any]]:
    local_hints = _collect_local_hints_from_parts(parts)
    hint_idx = 0
    replacements: list[tuple[str, str]] = []
    appended_hints: list[str] = []
    for part in parts:
        if not isinstance(part, Mapping) or not isinstance(t := part.get("type"), str) or t not in _IMAGE_PART_TYPES:
            continue
        url, _, _ = _extract_image_url_and_detail(part)
        if not url or _REMOTE_URL_RE.match(url):
            continue
        hint = local_hints[hint_idx] if hint_idx < len(local_hints) else None
        hint_idx += 1
        if hint and Path(hint).is_file():
            if not url.lower().startswith("data:image/"):
                continue
            from session_rules.user_view import _disk_matches_embedded

            if _disk_matches_embedded(Path(hint), url):
                continue
        if url.lower().startswith("data:image/"):
            from agent.conversation_compression_image_shrink import persist_wire_rendition

            saved = persist_wire_rendition(url)
            if saved is None:
                return None
            if hint:
                replacements.append((hint, saved.path))
            else:
                appended_hints.append(f"[Image attached at: {saved.path}]")
    if not replacements and not appended_hints:
        return parts
    out = [dict(p) if isinstance(p, Mapping) else p for p in parts]
    pending_replacements = list(replacements)
    for idx, part in enumerate(out):
        if isinstance(part, dict) and part.get("type") == "text":
            orig_text = str(part.get("text") or "")
            lines = orig_text.splitlines()
            changed_lines = False
            for li, line in enumerate(lines):
                if not pending_replacements:
                    break
                m_att = _IMAGE_ATTACHED_HINT_RE.fullmatch(line.strip())
                m_dir = None if m_att else _IMAGE_DIRECTIVE_RE.fullmatch(line.strip())
                parsed_path = m_att.group("ref").strip() if m_att else (unquote_directive_ref(m_dir.group("ref")) if m_dir else None)
                if not parsed_path:
                    continue
                for pi, (stale, fresh) in enumerate(pending_replacements):
                    if parsed_path == stale:
                        lines[li] = f"[Image attached at: {fresh}]" if m_att else f"@image:{format_image_directive_value(fresh)}"
                        pending_replacements.pop(pi)
                        changed_lines = True
                        break
            if changed_lines:
                out[idx] = {**part, "text": "\n".join(lines)}
    for _, fresh in pending_replacements:
        appended_hints.append(f"[Image attached at: {fresh}]")
    if appended_hints:
        hint_block = "\n".join(appended_hints)
        for idx, part in enumerate(out):
            if isinstance(part, dict) and part.get("type") == "text":
                existing = str(part.get("text") or "")
                out[idx] = {**part, "text": f"{existing}\n\n{hint_block}".strip()}
                return out
        out.insert(0, {"type": "text", "text": hint_block})
    return out


def normalize_user_row_in_place(
    msg: MutableMapping[str, Any],
    *,
    override: Any = None,
    wire_parts: Optional[list[dict[str, Any]]] = None,
    materialize_missing: bool = False,
) -> bool:
    effective = wire_parts
    if effective is None and isinstance(msg.get("content"), list):
        effective = msg["content"]
    if effective is None:
        return False
    if materialize_missing:
        materialized = _materialize_missing_inline_images(effective)
        if materialized is None:
            return False
        effective = materialized
    clean_c, api_c, api_p, meta = durable_user_row(msg, override=override, wire_parts=effective)
    msg["content"] = clean_c
    if api_c is not None:
        msg["api_content"] = api_c
    if api_p is not None:
        msg["api_parts"] = api_p
    if meta is not None:
        msg["display_metadata"] = meta
    return True


def append_injection_to_twin(
    msg: MutableMapping[str, Any],
    injection: str,
) -> tuple[Optional[str], Optional[str]]:
    if not injection:
        return (
            msg.get("api_content") if isinstance(msg.get("api_content"), str) else None,
            msg.get("api_parts") if isinstance(msg.get("api_parts"), str) else None,
        )
    twin = decode_api_parts(msg.get("api_parts"), msg.get("api_content"))
    if twin is None:
        return None, None
    parts = [dict(p) for p in twin["parts"]]
    parts.append({"type": "text", "text": injection})
    new_api_content = _durable_text_from_twin_parts(parts)
    new_api_parts = encode_api_parts(parts, new_api_content, input_len=len(parts))
    if new_api_content and new_api_parts:
        msg["api_content"] = new_api_content
        msg["api_parts"] = new_api_parts
    return new_api_content, new_api_parts


def merge_safe(prev: Mapping[str, Any], nxt: Mapping[str, Any]) -> bool:
    for candidate in (prev, nxt):
        if isinstance(candidate.get("content"), list):
            return False
        if has_valid_api_parts(candidate):
            return False
        meta = candidate.get("display_metadata")
        if isinstance(meta, Mapping) and meta.get(ATTACHMENTS_METADATA_KEY):
            return False
    return True


def carry_into_twin(msg: MutableMapping[str, Any], *, prefix: str = "", suffix: str = "") -> bool:
    raw_api_content = msg.get("api_content")
    if not isinstance(raw_api_content, str) or not raw_api_content:
        msg.pop("api_content", None)
        msg.pop("api_parts", None)
        return False

    twin = decode_api_parts(msg.get("api_parts"), raw_api_content)
    if twin is not None:
        parts = [dict(p) for p in twin["parts"]]
        if prefix:
            if parts and parts[0].get("type") == "text" and isinstance(parts[0].get("text"), str):
                parts[0] = {**parts[0], "text": prefix + parts[0]["text"]}
            else:
                parts.insert(0, {"type": "text", "text": prefix})
        if suffix:
            if parts and parts[-1].get("type") == "text" and isinstance(parts[-1].get("text"), str):
                parts[-1] = {**parts[-1], "text": parts[-1]["text"] + suffix}
            else:
                parts.append({"type": "text", "text": suffix})
        new_api_content = _durable_text_from_twin_parts(parts)
        new_api_parts = encode_api_parts(parts, new_api_content, input_len=len(parts))
        if new_api_content and new_api_parts:
            msg["api_content"] = new_api_content
            msg["api_parts"] = new_api_parts
            return True

    msg.pop("api_content", None)
    msg.pop("api_parts", None)
    return False


def update_twin_wire_ref(
    msg: MutableMapping[str, Any],
    slot_index: int,
    *,
    wire_path: str,
    wire_sha256: str,
    mime: str,
) -> bool:
    raw_api_content = msg.get("api_content")
    twin = decode_api_parts(msg.get("api_parts"), raw_api_content)
    if twin is None or slot_index < 0:
        return False
    parts = [dict(p) for p in twin["parts"]]
    seen = 0
    for idx, part in enumerate(parts):
        if isinstance(t := part.get("type"), str) and t in (_IMAGE_PART_TYPES | {"image_ref"}):
            if seen == slot_index:
                if t != "image_ref":
                    return False
                updated = dict(part)
                updated["wire_ref"] = f"{wire_sha256}/{Path(wire_path).name}"
                updated["wire_path"] = wire_path
                updated["wire_sha256"] = wire_sha256
                updated["wire_mime"] = mime
                parts[idx] = updated
                new_twin = encode_api_parts(parts, raw_api_content, input_len=twin.get("input_len"))
                if new_twin:
                    msg["api_parts"] = new_twin
                    return True
                return False
            seen += 1
    return False


def sanitize_user_row_for_memory(msg: Any) -> Any:
    if not isinstance(msg, Mapping):
        return msg
    cleaned = {k: v for k, v in msg.items() if k not in MODEL_ONLY_SIDECAR_FIELDS}
    if cleaned.get("role") != "user":
        return cleaned
    from session_rules.user_view import user_turn_view

    view = user_turn_view(cleaned, include_withheld=False)
    if view is not None and (isinstance(cleaned.get("content"), list) or view.legacy):
        cleaned["content"] = view.text or ("[image]" if view.attachments else "")
    elif view is None and isinstance(cleaned.get("content"), str):
        stripped = strip_registered_model_only_fences(cleaned["content"])
        if stripped != cleaned["content"]:
            cleaned["content"] = stripped
    elif view is None and isinstance(cleaned.get("content"), list):
        cleaned_parts = [
            strip_registered_model_only_fences(str(p.get("text") or ""))
            for p in cleaned["content"]
            if isinstance(p, Mapping) and p.get("type") == "text"
        ]
        cleaned["content"] = "\n\n".join(t for t in cleaned_parts if t.strip())
    meta = cleaned.get("display_metadata")
    if isinstance(meta, Mapping) and ("withheld_prompt" in meta or "typed_ask" in meta):
        rest = {k: v for k, v in meta.items() if k not in ("withheld_prompt", "typed_ask")}
        if rest:
            cleaned["display_metadata"] = rest
        else:
            cleaned.pop("display_metadata", None)
    return cleaned
