
from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple, Optional


class _ParsedTextHints(NamedTuple):
    caption: str
    attachments: list[UserAttachment]
    changed: bool
    saw_attached_hint: bool

from session_rules.turns import (
    STEER_DISPLAY_KIND,
    _IMAGE_PART_TYPES,
    is_compaction_summary_message,
    is_compression_continuation_marker,
    split_user_originated_turn,
    steer_display_text,
    withheld_prompt_text,
)


from agent.message_metadata import typed_ask_text
from session_rules.user_rows import (
    ATTACHMENTS_METADATA_KEY,
    _DEFAULT_IMAGE_CAPTION,
    _IMAGE_ATTACHED_HINT_RE,
    _IMAGE_DIRECTIVE_RE,
    _REMOTE_URL_RE,
    _SCREENSHOT_MARKER_RE,
    extract_native_input_ref,
    format_image_directive_value,
    is_model_only_text_block,
    strip_registered_model_only_fences,
    unquote_directive_ref,
)


@dataclass(frozen=True, slots=True)
class UserAttachment:
    kind: str
    ref: Optional[str] = None
    path: Optional[str] = None
    sha256: Optional[str] = None
    mime: Optional[str] = None
    name: Optional[str] = None
    embedded_data_url: Optional[str] = None


@dataclass(frozen=True, slots=True)
class UserTurnView:
    text: str
    attachments: tuple[UserAttachment, ...]
    legacy: bool = False
    attachment_separator: str = "\n"


def _image_part_url(part: Mapping[str, Any]) -> tuple[str, Optional[str]]:
    if part.get("type") == "image":
        src = part.get("source")
        if isinstance(src, Mapping) and src.get("type") == "base64" and isinstance(src.get("data"), str):
            mime = str(src.get("media_type") or "image/png").strip()
            return f"data:{mime};base64,{src['data']}", mime
        return "", None
    raw = part.get("image_url")
    url = raw.get("url", "") if isinstance(raw, Mapping) else (raw if isinstance(raw, str) else "")
    mime = None
    if isinstance(url, str) and url.lower().startswith("data:image/"):
        header = url[5:].split(";", 1)[0].strip().lower()
        if header.startswith("image/"):
            mime = header
    return (url if isinstance(url, str) else ""), mime


def _parse_text_hints(
    text: str,
    *,
    has_image_parts: bool = False,
) -> _ParsedTextHints:
    stripped_fences = strip_registered_model_only_fences(text)
    changed = stripped_fences != text
    saw_attached_hint = False
    kept_lines: list[str] = []
    attachments: list[UserAttachment] = []
    for line in stripped_fences.splitlines():
        s = line.strip()
        m_hint = _IMAGE_ATTACHED_HINT_RE.fullmatch(s)
        if m_hint:
            changed = True
            saw_attached_hint = True
            ref = m_hint.group("ref").strip()
            is_local = bool(m_hint.group("local"))
            native = extract_native_input_ref(ref) if is_local else None
            attachments.append(
                UserAttachment(
                    kind="image",
                    ref=native.rel_ref if native else ref,
                    path=ref if is_local else None,
                    sha256=native.sha256 if native else None,
                    name=native.name if native else (Path(ref).name if is_local else None),
                )
            )
            continue
        m_dir = _IMAGE_DIRECTIVE_RE.fullmatch(s)
        if m_dir:
            ref = unquote_directive_ref(m_dir.group("ref"))
            is_remote = bool(_REMOTE_URL_RE.match(ref))
            native = None if is_remote else extract_native_input_ref(ref)
            attachments.append(
                UserAttachment(
                    kind="image",
                    ref=native.rel_ref if native else ref,
                    path=None if is_remote else ref,
                    sha256=native.sha256 if native else None,
                    name=native.name if native else (None if is_remote else Path(ref).name),
                )
            )
            continue
        kept_lines.append(line)
    while kept_lines and not kept_lines[-1].strip():
        kept_lines.pop()
    if saw_attached_hint or has_image_parts:
        while kept_lines and _SCREENSHOT_MARKER_RE.fullmatch(kept_lines[-1].strip()):
            changed = True
            kept_lines.pop()
        while kept_lines and not kept_lines[-1].strip():
            kept_lines.pop()
    caption = "\n".join(kept_lines).strip()
    if (saw_attached_hint or has_image_parts) and caption == _DEFAULT_IMAGE_CAPTION:
        changed = True
        caption = ""
    return _ParsedTextHints(caption, attachments, changed, saw_attached_hint)


def _attachments_from_metadata(meta: Any) -> tuple[UserAttachment, ...]:
    if not isinstance(meta, Mapping):
        return ()
    raw = meta.get(ATTACHMENTS_METADATA_KEY)
    if not isinstance(raw, list):
        return ()
    out: list[UserAttachment] = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        out.append(
            UserAttachment(
                kind=str(item.get("kind") or "image"),
                ref=item.get("ref") if isinstance(item.get("ref"), str) else None,
                path=item.get("path") if isinstance(item.get("path"), str) else None,
                sha256=item.get("sha256") if isinstance(item.get("sha256"), str) else None,
                mime=item.get("mime") if isinstance(item.get("mime"), str) else None,
                name=item.get("name") if isinstance(item.get("name"), str) else None,
            )
        )
    return tuple(out)


def user_turn_view(row: Mapping[str, Any], *, include_withheld: bool = True) -> Optional[UserTurnView]:
    if not isinstance(row, Mapping) or row.get("role") != "user":
        return None
    if is_compression_continuation_marker(row):
        return None

    target: Mapping[str, Any] = row
    if is_compaction_summary_message(row):
        _, live = split_user_originated_turn(row)
        if live is None:
            return None
        target = live

    if (typed := withheld_prompt_text(target)) is not None:
        if include_withheld:
            return UserTurnView(text=typed, attachments=(), legacy=False)
        placeholder = target.get("content")
        return UserTurnView(text=placeholder if isinstance(placeholder, str) else "", attachments=(), legacy=False)
    if target.get("display_kind") == STEER_DISPLAY_KIND:
        steer_text = steer_display_text(target)
        if steer_text is not None:
            return UserTurnView(text=steer_text, attachments=(), legacy=False)

    content = target.get("content")
    meta = target.get("display_metadata")
    meta_attachments = _attachments_from_metadata(meta)

    if isinstance(content, list):
        last_img_idx = max(
            (
                idx
                for idx, part in enumerate(content)
                if isinstance(part, Mapping) and isinstance(t := part.get("type"), str) and t in (_IMAGE_PART_TYPES | {"image_ref"})
            ),
            default=-1,
        )
        has_img = last_img_idx >= 0
        text_chunks: list[str] = []
        hint_attachments: list[UserAttachment] = []
        image_parts: list[Mapping[str, Any]] = []
        any_changed = False
        saw_attached_hint = False
        for idx, part in enumerate(content):
            if not isinstance(part, Mapping):
                if isinstance(part, str) and part.strip():
                    parsed = _parse_text_hints(part, has_image_parts=has_img)
                    any_changed = any_changed or parsed.changed
                    saw_attached_hint = saw_attached_hint or parsed.saw_attached_hint
                    hint_attachments.extend(parsed.attachments)
                    if parsed.caption:
                        text_chunks.append(parsed.caption)
                continue
            ptype = part.get("type")
            if not isinstance(ptype, str):
                continue
            if ptype in {"text", "input_text", "output_text"}:
                raw_text = str(part.get("text") or "")
                if has_img and idx > last_img_idx and is_model_only_text_block(raw_text):
                    any_changed = True
                    continue
                if not has_img and not any(
                    _IMAGE_ATTACHED_HINT_RE.fullmatch(ln.strip()) for ln in raw_text.splitlines()
                ):
                    stripped = strip_registered_model_only_fences(raw_text)
                    if stripped != raw_text:
                        any_changed = True
                    if stripped.strip():
                        text_chunks.append(stripped)
                    continue
                parsed = _parse_text_hints(raw_text, has_image_parts=has_img)
                any_changed = any_changed or parsed.changed
                saw_attached_hint = saw_attached_hint or parsed.saw_attached_hint
                hint_attachments.extend(parsed.attachments)
                if parsed.caption:
                    text_chunks.append(parsed.caption)
            elif ptype in (_IMAGE_PART_TYPES | {"image_ref"}):
                image_parts.append(part)
        caption = "\n\n".join(text_chunks).strip()
        recorded_ask = typed_ask_text(target)
        if isinstance(recorded_ask, str) and recorded_ask.strip():
            ask_parsed = _parse_text_hints(recorded_ask, has_image_parts=has_img)
            caption = ask_parsed.caption
            any_changed = True
        if caption == _DEFAULT_IMAGE_CAPTION and (image_parts or saw_attached_hint):
            any_changed = True
            caption = ""
        merged_attachments: list[UserAttachment] = []
        for idx, part in enumerate(image_parts):
            url, mime = _image_part_url(part)
            hint = hint_attachments[idx] if idx < len(hint_attachments) else None
            if url and _REMOTE_URL_RE.match(url):
                merged_attachments.append(
                    UserAttachment(kind="image", ref=url, mime=mime)
                )
            else:
                embedded = url if url.lower().startswith("data:image/") else None
                merged_attachments.append(
                    UserAttachment(
                        kind="image",
                        ref=hint.ref if hint else None,
                        path=hint.path if hint else None,
                        sha256=hint.sha256 if hint else None,
                        mime=mime or (hint.mime if hint else None),
                        name=hint.name if hint else None,
                        embedded_data_url=embedded,
                    )
                )
        if not merged_attachments:
            merged_attachments = list(hint_attachments or meta_attachments)
        sep = "\n\n" if saw_attached_hint else "\n"
        return UserTurnView(
            text=caption,
            attachments=tuple(merged_attachments),
            legacy=bool(image_parts or any_changed),
            attachment_separator=sep,
        )

    if isinstance(content, str):
        parsed = _parse_text_hints(content)
        attachments = tuple(parsed.attachments) if parsed.attachments else meta_attachments
        recorded_ask = typed_ask_text(target)
        if isinstance(recorded_ask, str) and recorded_ask.strip():
            ask_parsed = _parse_text_hints(recorded_ask, has_image_parts=bool(attachments))
            caption = ask_parsed.caption
            changed = True
        else:
            caption = "" if (attachments and parsed.caption == "[screenshot]") else parsed.caption
            changed = parsed.changed
        return UserTurnView(
            text=caption,
            attachments=attachments,
            legacy=changed,
            attachment_separator="\n\n" if parsed.saw_attached_hint else "\n",
        )

    return UserTurnView(text="", attachments=meta_attachments, legacy=False)


def _disk_matches_embedded(path: Path, embedded_data_url: str) -> bool:
    _, _, b64 = embedded_data_url.partition(",")
    if not b64:
        return False
    try:
        import base64

        return path.read_bytes() == base64.b64decode(b64, validate=True)
    except Exception:
        return False


def render_user_turn_for_display(
    view: UserTurnView,
    *,
    inline_images: bool = True,
    home: Optional[Path] = None,
    file_exists: Optional[Callable[[Path], bool]] = None,
) -> str:
    attachment_lines: list[str] = []

    exists_fn = file_exists if file_exists is not None else (lambda p: p.is_file())
    for att in view.attachments:
        if att.ref and _REMOTE_URL_RE.match(att.ref):
            attachment_lines.append(f"@image:{format_image_directive_value(att.ref)}")
            continue
        resolved_path: Optional[Path] = None
        if att.path:
            resolved_path = Path(att.path)
        elif att.ref and home is not None and "/" in att.ref:
            candidate = home / "cache" / "documents" / "native-inputs" / att.ref
            resolved_path = candidate if exists_fn(candidate) else (home / "native-inputs" / att.ref)
        elif att.ref and Path(att.ref).is_absolute():
            resolved_path = Path(att.ref)

        disk_ok = False
        if resolved_path is not None:
            try:
                disk_ok = bool(exists_fn(resolved_path))
                if disk_ok and file_exists is None and att.embedded_data_url:
                    disk_ok = _disk_matches_embedded(resolved_path, att.embedded_data_url)
            except OSError:
                disk_ok = False

        if disk_ok and resolved_path is not None:
            attachment_lines.append(f"@image:{format_image_directive_value(str(resolved_path))}")
        elif inline_images and att.embedded_data_url:
            attachment_lines.append(att.embedded_data_url)
        elif resolved_path is not None and not att.embedded_data_url:
            attachment_lines.append(f"@image:{format_image_directive_value(str(resolved_path))}")
        else:
            attachment_lines.append("[image]")

    if view.text and attachment_lines:
        return view.text + view.attachment_separator + "\n".join(attachment_lines)
    if attachment_lines:
        return "\n".join(attachment_lines)
    return view.text


def strip_legacy_summary_fences(text: str) -> str:
    cleaned = strip_registered_model_only_fences(text)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()
