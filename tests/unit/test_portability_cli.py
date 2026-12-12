"""Offline unit & CLI tests for cmf/v1 portability and importers/exporters."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

import contextdb
from contextdb.cli import main as cli_main
from contextdb.core.config import ContextDBConfig
from contextdb.core.exceptions import ConfigError
from contextdb.core.models import MemoryItem, MemoryStatus, MemoryType
from contextdb.portability import (
    CMF_SCHEMA_VERSION,
    export_memories,
    export_portable_memories,
    import_memories,
    parse_portable_memories,
)


def _offline_config(tmp_path: Path, name: str = "portability.db") -> ContextDBConfig:
    return ContextDBConfig(
        storage_url=f"sqlite:///{tmp_path}/{name}",
        embedding_model="mock",
        embedding_dim=32,
        llm_model="mock",
        llm_api_key="mock",
        enable_entity_graph=False,
        enable_multi_graph=False,
        enable_rl_manager=False,
        enable_audit=True,
        enable_auto_link=False,
        pii_action="redact",
    )


# --------------------------------------------------------------------------- #
# Auto-detection, parsing across all 5 formats, deduplication & validation
# --------------------------------------------------------------------------- #


def test_parse_cmf_v1_jsonl_array_and_envelope() -> None:
    jsonl = (
        '{"schema":"cmf/v1","kind":"factual","id":"m-1","content":"Prefers window seats",'
        '"epistemic_source":"user_stated","confidence":0.95,"entity":"travel",'
        '"attribute":"seat_preference","action_relevant":true,"confirmed":true,'
        '"created_at":"2026-01-10T12:00:00Z","expires_at":null}\n'
        '{"schema":"cmf/v1","kind":"experiential","id":"m-2",'
        '"content":"Retry tool calls with backoff","epistemic_source":"agent_inferred",'
        '"confidence":0.8,"entity":null,"attribute":null,"action_relevant":false,'
        '"confirmed":false,"created_at":"2026-01-11T08:30:00+00:00","expires_at":null}\n'
        '{"schema":"cmf/v1","kind":"relation","id":"r-1","subject_entity":"Alice",'
        '"relation":"works_at","object_entity":"Acme","epistemic_source":"third_party",'
        '"confidence":0.6,"created_at":"2026-01-12T00:00:00Z","expires_at":null}\n'
    )
    bundle = parse_portable_memories(jsonl, fmt="auto")
    assert bundle.schema_version == CMF_SCHEMA_VERSION
    assert bundle.format_detected == "cmf_v1"
    assert bundle.skipped == 0
    assert len(bundle.records) == 3

    first = bundle.records[0]
    assert first.content == "Prefers window seats"
    assert first.epistemic_source == "user_stated"
    assert first.confidence == 0.95
    assert first.entity == "travel"
    assert first.attribute == "seat_preference"
    assert first.action_relevant is True
    assert first.confirmed is True
    assert first.created_at == datetime(2026, 1, 10, 12, 0, tzinfo=timezone.utc)

    assert bundle.records[1].memory_type == MemoryType.EXPERIENTIAL
    assert bundle.records[1].epistemic_source == "agent_inferred"
    assert bundle.records[2].content == "Alice works_at Acme"
    assert bundle.records[2].epistemic_source == "third_party"

    # Envelope with `jsonl` and JSON array shapes both auto-detect as cmf_v1.
    env_bundle = parse_portable_memories({"schema": "cmf/v1", "jsonl": jsonl})
    assert env_bundle.format_detected == "cmf_v1"
    assert len(env_bundle.records) == 3

    array_records = [json.loads(line) for line in jsonl.splitlines()]
    arr_bundle = parse_portable_memories(json.dumps(array_records))
    assert arr_bundle.format_detected == "cmf_v1"
    assert len(arr_bundle.records) == 3


def test_parse_chatgpt_format_auto_and_timestamps() -> None:
    payload = json.dumps(
        {
            "memories": [
                {
                    "id": "cg-1",
                    "content": "Lives in Seattle",
                    "created_at": "2025-11-01T09:00:00Z",
                },
                {
                    "id": "cg-2",
                    "text": "Prefers espresso in the morning",
                    "created": 1730451600,
                },
                {
                    "id": "cg-dup",
                    "content": "  lives   in   SEATTLE ",
                },
            ]
        }
    )
    bundle = parse_portable_memories(payload, fmt="auto")
    assert bundle.format_detected == "chatgpt"
    assert len(bundle.records) == 2
    assert bundle.skipped == 1
    assert bundle.records[0].content == "Lives in Seattle"
    assert bundle.records[0].source_id == "cg-1"
    assert bundle.records[1].content == "Prefers espresso in the morning"
    assert bundle.records[1].created_at is not None

    # List of plain strings also auto-detects as ChatGPT memory list.
    str_bundle = parse_portable_memories(["Uses Vim keybindings", "Uses Vim keybindings"])
    assert str_bundle.format_detected == "chatgpt"
    assert len(str_bundle.records) == 1
    assert str_bundle.skipped == 1


def test_parse_claude_xml_and_json_formats() -> None:
    xml_payload = """
    <userMemories>
      <memory>Prefers Python 3.12 &amp; strict mypy</memory>
      <memory>Allergic to peanuts</memory>
      <memory>   </memory>
      <memory>allergic to peanuts</memory>
    </userMemories>
    """
    xml_bundle = parse_portable_memories(xml_payload, fmt="auto", default_source="user_stated")
    assert xml_bundle.format_detected == "claude"
    assert len(xml_bundle.records) == 2
    assert xml_bundle.skipped == 2
    assert xml_bundle.records[0].content == "Prefers Python 3.12 & strict mypy"
    assert xml_bundle.records[1].content == "Allergic to peanuts"

    json_payload = json.dumps(
        {
            "conversations_memory": "- Works on distributed systems\n- Prefers concise summaries",
            "project_memories": {
                "proj-alpha": "- Uses PostgreSQL 16 for integration tests",
            },
        }
    )
    json_bundle = parse_portable_memories(json_payload, fmt="auto")
    assert json_bundle.format_detected == "claude"
    assert len(json_bundle.records) == 3
    assert any("project:proj-alpha" in r.tags for r in json_bundle.records)


def test_parse_mem0_format() -> None:
    payload = json.dumps(
        {
            "results": [
                {
                    "id": "mem0-1",
                    "memory": "Prefers aisle seats on long flights",
                    "hash": "abc123",
                    "user_id": "u-test",
                    "categories": ["travel", "preferences"],
                    "metadata": {"origin": "chat"},
                    "created_at": "2025-12-01T10:00:00Z",
                },
                {
                    "id": "mem0-2",
                    "memory": "Prefers aisle seats on long flights",
                    "hash": "abc123",
                    "user_id": "u-test",
                },
                {
                    "id": "mem0-3",
                    "memory": "",
                    "user_id": "u-test",
                },
            ]
        }
    )
    bundle = parse_portable_memories(payload, fmt="auto")
    assert bundle.format_detected == "mem0"
    assert len(bundle.records) == 1
    assert bundle.skipped == 2
    rec = bundle.records[0]
    assert rec.content == "Prefers aisle seats on long flights"
    assert rec.tags == ["travel", "preferences"]
    assert rec.metadata["origin"] == "chat"
    assert rec.metadata["mem0_hash"] == "abc123"


def test_parse_markdown_memory_md_and_dedup() -> None:
    md = """---
title: Local Agent Memory
---
<!-- schema: cmf/v1 -->
# Agent Memory

> Auto-generated portable snapshot.

## Factual

- Prefers dark mode in editors
* Speaks English and Spanish
- [x] Prefers dark mode in editors

## Experiential

1. Run ruff before committing

```python
# Code fences are ignored
ignored = True
```
"""
    bundle = parse_portable_memories(md, fmt="auto", default_source="agent_inferred")
    assert bundle.format_detected == "markdown"
    assert len(bundle.records) == 3
    assert bundle.skipped == 1
    assert bundle.records[0].content == "Prefers dark mode in editors"
    assert bundle.records[0].epistemic_source == "agent_inferred"
    assert bundle.records[0].memory_type == MemoryType.FACTUAL
    assert bundle.records[2].content == "Run ruff before committing"
    assert bundle.records[2].memory_type == MemoryType.EXPERIENTIAL


def test_parse_validation_errors() -> None:
    with pytest.raises(ValueError, match="Unsupported import format"):
        parse_portable_memories("hello", fmt="invalid")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Unsupported default_source"):
        parse_portable_memories("- fact", default_source="unknown")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="empty"):
        parse_portable_memories("   ")

    with pytest.raises(ValueError, match="Unsupported cmf_v1"):
        parse_portable_memories(
            json.dumps({"schema": "cmf/v99", "content": "bad"}),
            fmt="cmf_v1",
        )

    with pytest.raises(ValueError, match="Confidence must be between"):
        parse_portable_memories(
            json.dumps({"schema": "cmf/v1", "content": "bad", "confidence": 1.5}),
            fmt="cmf_v1",
        )


def test_export_portable_memories_is_deterministic() -> None:
    t1 = datetime(2026, 2, 1, 10, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 2, 2, 10, 0, tzinfo=timezone.utc)
    m1 = MemoryItem(
        id="id-1",
        content="Likes green tea",
        memory_type=MemoryType.FACTUAL,
        event_time=t1,
        created_at=t1,
        epistemic_source="user_stated",
        confidence=0.9,
    )
    m2 = MemoryItem(
        id="id-2",
        content="Always check tests before pushing",
        memory_type=MemoryType.EXPERIENTIAL,
        event_time=t2,
        created_at=t2,
        epistemic_source="agent_inferred",
        confidence=0.8,
    )

    out_a = export_portable_memories([m1, m2], fmt="cmf_v1")
    out_b = export_portable_memories([m2, m1], fmt="cmf_v1")
    assert out_a == out_b

    lines = out_a.strip().splitlines()
    assert len(lines) == 2
    rec0: dict[str, Any] = json.loads(lines[0])
    assert rec0["schema"] == CMF_SCHEMA_VERSION
    assert rec0["id"] == "id-1"
    assert rec0["kind"] == "factual"

    md_a = export_portable_memories([m1, m2], fmt="markdown")
    md_b = export_portable_memories([m2, m1], fmt="markdown")
    assert md_a == md_b
    assert "<!-- schema: cmf/v1 -->" in md_a
    assert "## Factual" in md_a
    assert "- Likes green tea" in md_a
    assert "## Experiential" in md_a
    assert "- Always check tests before pushing" in md_a


# --------------------------------------------------------------------------- #
# Full local SQLite import_memories -> export_memories round-trip
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_sqlite_import_dry_run_commit_and_cmf_roundtrip(tmp_path: Path) -> None:
    cmf_input = (
        '{"schema":"cmf/v1","kind":"factual","id":"orig-1",'
        '"content":"User timezone is America/Los_Angeles",'
        '"epistemic_source":"user_stated","confidence":0.95,'
        '"entity":"profile","attribute":"timezone",'
        '"action_relevant":true,"confirmed":true,'
        '"created_at":"2026-03-01T12:00:00Z","expires_at":null,'
        '"tags":["profile","tz"]}\n'
        '{"schema":"cmf/v1","kind":"experiential","id":"orig-2",'
        '"content":"Keep replies under three sentences",'
        '"epistemic_source":"agent_inferred","confidence":0.8,'
        '"entity":null,"attribute":null,'
        '"action_relevant":false,"confirmed":false,'
        '"created_at":"2026-03-02T12:00:00Z","expires_at":null}\n'
        '{"schema":"cmf/v1","kind":"factual","id":"orig-dup",'
        '"content":"User timezone is America/Los_Angeles",'
        '"epistemic_source":"user_stated","confidence":0.95,'
        '"entity":"profile","attribute":"timezone"}\n'
    )

    db1 = contextdb.init(config=_offline_config(tmp_path, "db1.db"))
    try:
        # 1. Dry-run writes zero rows.
        dry = await import_memories(db1, cmf_input, user_id="alice", dry_run=True)
        assert dry.dry_run is True
        assert dry.format_detected == "cmf_v1"
        assert dry.imported == 0
        assert dry.skipped == 1
        assert dry.memory_ids == []
        assert len(dry.records) == 2

        empty_export = await export_memories(db1, user_id="alice", fmt="cmf_v1")
        assert empty_export == ""

        # 2. Commit writes the two deduplicated memories for alice only.
        committed = await import_memories(db1, cmf_input, user_id="alice", dry_run=False)
        assert committed.dry_run is False
        assert committed.imported == 2
        assert committed.skipped == 1
        assert len(committed.memory_ids) == 2

        # Other users see nothing.
        assert await export_memories(db1, user_id="bob", fmt="cmf_v1") == ""

        # 3. Export as cmf_v1 JSONL and verify fields survived.
        exported_jsonl = await export_memories(db1, user_id="alice", fmt="cmf_v1")
        exported_rows = [json.loads(line) for line in exported_jsonl.splitlines() if line.strip()]
        assert len(exported_rows) == 2
        by_kind = {row["kind"]: row for row in exported_rows}
        assert by_kind["factual"]["content"] == "User timezone is America/Los_Angeles"
        assert by_kind["factual"]["confirmed"] is True
        assert by_kind["factual"]["epistemic_source"] == "user_stated"
        assert by_kind["factual"]["entity"] == "profile"
        assert by_kind["factual"]["attribute"] == "timezone"
        assert by_kind["experiential"]["content"] == "Keep replies under three sentences"
        assert by_kind["experiential"]["epistemic_source"] == "agent_inferred"

        # 4. Export as Markdown and verify human-readable portable MEMORY.md.
        exported_md = await export_memories(db1, user_id="alice", fmt="markdown")
        assert "<!-- schema: cmf/v1 -->" in exported_md
        assert "- User timezone is America/Los_Angeles" in exported_md
        assert "- Keep replies under three sentences" in exported_md
    finally:
        await db1.close()

    # 5. Round-trip exported cmf/v1 JSONL into a brand-new SQLite database.
    db2 = contextdb.init(config=_offline_config(tmp_path, "db2.db"))
    try:
        reimported = await import_memories(db2, exported_jsonl, user_id="alice")
        assert reimported.format_detected == "cmf_v1"
        assert reimported.imported == 2
        assert reimported.skipped == 0

        re_exported = await export_memories(db2, user_id="alice", fmt="cmf_v1")
        rows_2 = [json.loads(line) for line in re_exported.splitlines() if line.strip()]
        assert {r["content"] for r in rows_2} == {
            "User timezone is America/Los_Angeles",
            "Keep replies under three sentences",
        }
        factual_2 = next(r for r in rows_2 if r["kind"] == "factual")
        assert factual_2["confirmed"] is True
        assert factual_2["entity"] == "profile"
        assert factual_2["attribute"] == "timezone"
    finally:
        await db2.close()


@pytest.mark.asyncio
async def test_export_include_archived_and_scoped_user_enforcement(tmp_path: Path) -> None:
    db = contextdb.init(user_id="alice", config=_offline_config(tmp_path, "archive.db"))
    try:
        # Scoped client cannot import or export as another user.
        with pytest.raises(ConfigError):
            await import_memories(db, "- secret", user_id="bob")
        with pytest.raises(ConfigError):
            await export_memories(db, user_id="bob")

        m_active = await db.add(
            "Current preference: tea",
            epistemic_source="user_stated",
            user_id="alice",
        )
        m_archived = await db.add(
            "Old archived note",
            epistemic_source="user_stated",
            user_id="alice",
        )
        m_deleted = await db.add(
            "Soft deleted note",
            epistemic_source="user_stated",
            user_id="alice",
        )
        m_expired = await db.add(
            "Expired note",
            epistemic_source="user_stated",
            user_id="alice",
        )
        store = db._require_store()
        await store.update(m_archived.id, status=MemoryStatus.ARCHIVED)
        await store.update(
            m_expired.id,
            valid_until=datetime.now(tz=timezone.utc) - timedelta(hours=1),
        )
        await db.delete(m_deleted.id, hard=False)

        active_only = await export_memories(
            db, user_id="alice", fmt="cmf_v1", include_archived=False
        )
        active_contents = {
            json.loads(line)["content"] for line in active_only.splitlines() if line.strip()
        }
        assert active_contents == {m_active.content}

        with_archived = await export_memories(
            db, user_id="alice", fmt="cmf_v1", include_archived=True
        )
        archived_contents = {
            json.loads(line)["content"] for line in with_archived.splitlines() if line.strip()
        }
        assert m_active.content in archived_contents
        assert m_archived.content in archived_contents
        assert m_expired.content in archived_contents
        assert m_deleted.content not in archived_contents
    finally:
        await db.close()


# --------------------------------------------------------------------------- #
# End-to-end CLI tests (direct main([...]) and subprocess)
# --------------------------------------------------------------------------- #


def test_cli_import_and_export_via_main(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for env_var in (
        "OPENAI_API_KEY",
        "CONTEXTDB_LLM_API_KEY",
        "CONTEXTDB_EMBEDDING_API_KEY",
        "CONTEXTDB_EMBEDDING_MODEL",
        "CONTEXTDB_EMBEDDING_BASE_URL",
        "CONTEXTDB_LLM_BASE_URL",
    ):
        monkeypatch.delenv(env_var, raising=False)

    db_path = tmp_path / "cli_main.db"
    src_file = tmp_path / "chatgpt_memories.json"
    src_file.write_text(
        json.dumps(
            {
                "memories": [
                    {"id": "1", "content": "Uses macOS for development"},
                    {"id": "2", "content": "Prefers pytest over unittest"},
                ]
            }
        ),
        encoding="utf-8",
    )

    # Dry-run import.
    rc = cli_main(
        [
            "import",
            str(src_file),
            "--db",
            str(db_path),
            "--from",
            "chatgpt",
            "--user-id",
            "default",
            "--dry-run",
        ]
    )
    assert rc == 0
    dry_out = json.loads(capsys.readouterr().out)
    assert dry_out["dry_run"] is True
    assert dry_out["format_detected"] == "chatgpt"
    assert dry_out["imported"] == 0
    assert dry_out["parsed"] == 2

    # Real import.
    rc = cli_main(
        [
            "import",
            str(src_file),
            "--db",
            str(db_path),
            "--from",
            "auto",
            "--user-id",
            "default",
        ]
    )
    assert rc == 0
    imp_out = json.loads(capsys.readouterr().out)
    assert imp_out["dry_run"] is False
    assert imp_out["format_detected"] == "chatgpt"
    assert imp_out["imported"] == 2

    # Export to cmf_v1 JSONL file.
    out_jsonl = tmp_path / "exported.jsonl"
    rc = cli_main(
        [
            "export",
            "--db",
            str(db_path),
            "--format",
            "cmf_v1",
            "--user-id",
            "default",
            "-o",
            str(out_jsonl),
        ]
    )
    assert rc == 0
    exp_summary = json.loads(capsys.readouterr().out)
    assert exp_summary["exported"] == 2
    assert exp_summary["format"] == "cmf_v1"

    lines = [line for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    contents = {json.loads(line)["content"] for line in lines}
    assert contents == {
        "Uses macOS for development",
        "Prefers pytest over unittest",
    }

    # Export to Markdown on stdout (no -o).
    rc = cli_main(
        [
            "export",
            "--db",
            str(db_path),
            "--format",
            "markdown",
            "--user-id",
            "default",
        ]
    )
    assert rc == 0
    md_stdout = capsys.readouterr().out
    assert "<!-- schema: cmf/v1 -->" in md_stdout
    assert "- Uses macOS for development" in md_stdout
    assert "- Prefers pytest over unittest" in md_stdout


def test_cli_subprocess_roundtrip(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in {
            "OPENAI_API_KEY",
            "CONTEXTDB_LLM_API_KEY",
            "CONTEXTDB_EMBEDDING_API_KEY",
            "CONTEXTDB_EMBEDDING_MODEL",
            "CONTEXTDB_EMBEDDING_BASE_URL",
            "CONTEXTDB_LLM_BASE_URL",
        }
    }
    env["PYTHONPATH"] = str(repo_root)

    md_file = tmp_path / "MEMORY.md"
    md_file.write_text(
        "# Memory\n\n- Prefers dark roast coffee\n- Works in UTC+0\n",
        encoding="utf-8",
    )
    db1 = tmp_path / "sub1.db"
    db2 = tmp_path / "sub2.db"
    bundle_file = tmp_path / "bundle.jsonl"

    proc_import = subprocess.run(
        [
            sys.executable,
            "-m",
            "contextdb.cli",
            "import",
            str(md_file),
            "--db",
            str(db1),
            "--from",
            "markdown",
            "--user-id",
            "dev-user",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert json.loads(proc_import.stdout)["imported"] == 2

    subprocess.run(
        [
            sys.executable,
            "-m",
            "contextdb.cli",
            "export",
            "--db",
            str(db1),
            "--format",
            "cmf_v1",
            "--user-id",
            "dev-user",
            "-o",
            str(bundle_file),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )

    proc_reimport = subprocess.run(
        [
            sys.executable,
            "-m",
            "contextdb.cli",
            "import",
            str(bundle_file),
            "--db",
            str(db2),
            "--from",
            "cmf_v1",
            "--user-id",
            "dev-user",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert json.loads(proc_reimport.stdout)["imported"] == 2

    proc_export_md = subprocess.run(
        [
            sys.executable,
            "-m",
            "contextdb.cli",
            "export",
            "--db",
            str(db2),
            "--format",
            "markdown",
            "--user-id",
            "dev-user",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert "- Prefers dark roast coffee" in proc_export_md.stdout
    assert "- Works in UTC+0" in proc_export_md.stdout
