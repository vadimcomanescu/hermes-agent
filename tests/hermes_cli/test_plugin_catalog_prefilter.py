"""Tests for narrow catalog pre-filtering (category and default_only)."""

from __future__ import annotations

from pathlib import Path

from hermes_cli import catalog_platforms, default_plugins, plugin_catalog as pc

_SHA_A = "a" * 40
_SHA_B = "b" * 40


def _write_entry(directory: Path, filename: str, body: str) -> Path:
    path = directory / filename
    path.write_text(body, encoding="utf-8")
    return path


def test_real_catalog_category_and_default_filters_match_full_load(monkeypatch) -> None:
    """Filtered reads over the real in-tree catalog must match full load_catalog()
    while avoiding yaml.safe_load on thousands of unrelated files."""
    pc._YAML_CACHE.clear()
    parse_calls = 0
    real_safe_load = pc.yaml.safe_load

    def counting_safe_load(text):
        nonlocal parse_calls
        parse_calls += 1
        return real_safe_load(text)

    monkeypatch.setattr(pc.yaml, "safe_load", counting_safe_load)

    platform_entries = pc.load_catalog(category="platform")
    platform_parses = parse_calls

    pc._YAML_CACHE.clear()
    parse_calls = 0
    default_entries = pc.load_catalog(default_only=True)
    default_parses = parse_calls

    pc._YAML_CACHE.clear()
    parse_calls = 0
    all_entries = pc.load_catalog()
    full_parses = parse_calls

    assert [e.to_dict() for e in platform_entries] == [
        e.to_dict() for e in all_entries if e.category == "platform"
    ]
    assert [e.to_dict() for e in default_entries] == [
        e.to_dict() for e in all_entries if e.default
    ]
    assert full_parses > 1000
    assert platform_parses < full_parses // 5
    assert default_parses < full_parses // 20


def test_category_prefilter_handles_tricky_yaml_syntax(tmp_path: Path) -> None:
    """Quoted, commented, multiline, flow-style, escaped, and description-embedded
    YAML forms must never be missed by the raw-text pre-filter."""
    _write_entry(
        tmp_path,
        "plain.yaml",
        f"name: plain-plat\nrepo: https://github.com/o/a\nsha: {_SHA_A}\ndescription: ok\nmaintainer: m\ncategory: platform\n",
    )
    _write_entry(
        tmp_path,
        "quoted.yaml",
        f'name: quoted-plat\nrepo: https://github.com/o/b\nsha: {_SHA_A}\ndescription: ok\nmaintainer: m\ncategory: "platform" # chat\n',
    )
    _write_entry(
        tmp_path,
        "single-quoted.yaml",
        f"name: sq-plat\nrepo: https://github.com/o/c\nsha: {_SHA_A}\ndescription: ok\nmaintainer: m\ncategory: 'platform'\n",
    )
    _write_entry(
        tmp_path,
        "multiline.yaml",
        f"name: ml-plat\nrepo: https://github.com/o/d\nsha: {_SHA_A}\ndescription: ok\nmaintainer: m\ncategory: >-\n  platform\n",
    )
    _write_entry(
        tmp_path,
        "escaped.yaml",
        f'name: esc-plat\nrepo: https://github.com/o/e\nsha: {_SHA_A}\ndescription: ok\nmaintainer: m\ncategory: "\\u0070latform"\n',
    )
    _write_entry(
        tmp_path,
        "flow.yaml",
        f'{{name: flow-plat, repo: "https://github.com/o/f", sha: "{_SHA_A}", description: ok, maintainer: m, category: platform}}\n',
    )
    _write_entry(
        tmp_path,
        "desc-mentions-category.yaml",
        f'name: desc-tools\nrepo: https://github.com/o/g\nsha: {_SHA_A}\ndescription: "mentions category: platform"\nmaintainer: m\ncategory: tools\n',
    )
    _write_entry(
        tmp_path,
        "omitted-category.yaml",
        f"name: implicit-desktop\nrepo: https://github.com/o/h\nsha: {_SHA_A}\ndescription: ok\nmaintainer: m\n",
    )
    _write_entry(
        tmp_path,
        "versioned-default.yaml",
        f'name: ver-def\nrepo: https://github.com/o/i\nsha: {_SHA_A}\ndescription: ok\nmaintainer: m\ntier: official\ncategory: tools\ndefault: ">=0.0.1"\n',
    )

    pc._YAML_CACHE.clear()
    platforms = [e.name for e in pc.load_catalog(tmp_path, category="platform")]
    assert platforms == ["esc-plat", "flow-plat", "ml-plat", "plain-plat", "quoted-plat", "sq-plat"]

    desktops = [e.name for e in pc.load_catalog(tmp_path, category="desktop")]
    assert desktops == ["implicit-desktop"]

    defaults = [e.name for e in pc.load_catalog(tmp_path, default_only=True)]
    assert defaults == ["ver-def"]


def test_entries_from_live_payload_filtered_preserves_curated_defaults_and_empty_category(
    tmp_path: Path, monkeypatch
) -> None:
    """Filtered live-payload merge preserves curated in-tree default=true inheritance and
    returns [] (not None) when a valid live doc has zero entries in the requested category."""
    _write_entry(
        tmp_path,
        "curated-one.yaml",
        f"name: curated-one\nrepo: https://github.com/o/c1\nsha: {_SHA_A}\ndescription: d\nmaintainer: m\ntier: official\ncategory: tools\ndefault: true\n",
    )
    _write_entry(
        tmp_path,
        "other-tool.yaml",
        f"name: other-tool\nrepo: https://github.com/o/ot\nsha: {_SHA_B}\ndescription: d\nmaintainer: m\ntier: community\ncategory: tools\n",
    )
    monkeypatch.setattr(pc, "get_catalog_dir", lambda: tmp_path)
    monkeypatch.setattr(pc, "in_tree_catalog_time", lambda: 100.0)
    pc._YAML_CACHE.clear()

    payload = {
        "generated_at": "2026-12-01T00:00:00Z",
        "entries": [
            # Live entry omits curated "default" key at the same sha; in-tree default=true must carry over.
            {
                "name": "curated-one",
                "repo": "https://github.com/o/c1",
                "sha": _SHA_A,
                "description": "d",
                "maintainer": "m",
                "tier": "official",
                "category": "tools",
            },
            {
                "name": "other-tool",
                "repo": "https://github.com/o/ot",
                "sha": _SHA_B,
                "description": "d",
                "maintainer": "m",
                "tier": "community",
                "category": "tools",
            },
        ],
    }

    defaults = pc.entries_from_live_payload(payload, default_only=True)
    assert defaults is not None and [e.name for e in defaults] == ["curated-one"]
    assert defaults[0].default is True

    no_platforms = pc.entries_from_live_payload(payload, category="platform")
    assert no_platforms == []


def test_callers_stay_compatible_with_zero_arg_monkeypatched_loaders(monkeypatch) -> None:
    entry = pc.entry_from_mapping(
        {
            "name": "stub-plat",
            "repo": "https://github.com/o/s",
            "sha": _SHA_A,
            "description": "d",
            "maintainer": "m",
            "tier": "official",
            "category": "platform",
            "default": True,
        },
        "test",
    )
    assert entry is not None
    monkeypatch.setattr(pc, "load_catalog_live", lambda: [entry])
    monkeypatch.setattr(pc, "load_catalog_cached", lambda: [entry])
    monkeypatch.setattr(pc, "load_catalog", lambda: [entry])

    assert [e.name for e in catalog_platforms._catalog_entries(allow_network=True)] == ["stub-plat"]
    assert [e.name for e in catalog_platforms._catalog_entries(allow_network=False)] == ["stub-plat"]
    assert [e.name for e in default_plugins.default_entries()] == ["stub-plat"]
