"""Open ``cmf/v1`` memory portability contract and offline importers/exporters.

This module implements the single-node, offline portability layer for
ContextDB:

* ``CMF_SCHEMA_VERSION = "cmf/v1"`` — canonical newline-delimited JSON
  (JSONL) record contract for portable agent memory.
* :func:`parse_portable_memories` — auto-detecting and explicit parsers for
  ``cmf_v1`` (JSONL, JSON array, or JSON envelope), ChatGPT ``memories.json``,
  Claude memory exports (XML ``<userMemories>`` or JSON), Mem0 JSON, and
  Markdown (``MEMORY.md``), with validation and deduplication.
* :func:`export_portable_memories` — deterministic serializer for ``cmf/v1``
  JSONL and portable ``MEMORY.md`` Markdown.
* :func:`import_memories` / :func:`export_memories` — async helpers operating
  directly on a local :class:`~contextdb.client.ContextDB` instance.
"""

from __future__ import annotations

import html
import json
import math
import re
from collections.abc import Iterable
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal, cast

from pydantic import BaseModel, Field

from contextdb.core.models import (
    EpistemicSource,
    MemoryItem,
    MemoryStatus,
    MemoryType,
)

if TYPE_CHECKING:
    from contextdb.client import ContextDB

CMF_SCHEMA_VERSION = "cmf/v1"

ImportFormat = Literal["auto", "cmf_v1", "chatgpt", "claude", "mem0", "markdown"]
DetectedFormat = Literal["cmf_v1", "chatgpt", "claude", "mem0", "markdown"]
ExportFormat = Literal["cmf_v1", "markdown"]

SUPPORTED_IMPORT_FORMATS: tuple[ImportFormat, ...] = (
    "auto",
    "cmf_v1",
    "chatgpt",
    "claude",
    "mem0",
    "markdown",
)
SUPPORTED_EXPORT_FORMATS: tuple[ExportFormat, ...] = ("cmf_v1", "markdown")

_VALID_EPISTEMIC_SOURCES: frozenset[str] = frozenset(
    {"user_stated", "agent_inferred", "third_party"}
)
_DEFAULT_IMPORT_CONFIDENCE = 0.85

_CLAUDE_XML_MARKER_RE = re.compile(
    r"<\s*(userMemories|user_memories|memory)\b",
    re.IGNORECASE,
)
_CLAUDE_TAG_ITEM_RE = re.compile(
    r"<\s*(?:memory|item)\b[^>]*>(.*?)</\s*(?:memory|item)\s*>",
    re.IGNORECASE | re.DOTALL,
)
_CLAUDE_WRAPPER_RE = re.compile(
    r"<\s*(?:userMemories|user_memories|memories)\b[^>]*>(.*?)</\s*(?:userMemories|user_memories|memories)\s*>",
    re.IGNORECASE | re.DOTALL,
)
_YAML_FRONTMATTER_RE = re.compile(r"\A---\s*\n.*?\n---\s*(?:\n|\Z)", re.DOTALL)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_BULLET_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+(?:\[[ xX]\]\s+)?(.+?)\s*$")
_HRULE_RE = re.compile(r"^\s*(?:[-*_]\s*){3,}$")

_SECTION_MEMORY_TYPES: dict[str, MemoryType] = {
    "factual": MemoryType.FACTUAL,
    "facts": MemoryType.FACTUAL,
    "factual memory": MemoryType.FACTUAL,
    "factual memories": MemoryType.FACTUAL,
    "experiential": MemoryType.EXPERIENTIAL,
    "experiential memory": MemoryType.EXPERIENTIAL,
    "experiential memories": MemoryType.EXPERIENTIAL,
    "working": MemoryType.WORKING,
    "working memory": MemoryType.WORKING,
    "working memories": MemoryType.WORKING,
}
_GENERIC_HEADINGS: frozenset[str] = frozenset(
    {"memory", "memories", "agent memory", "user memory", "user memories"}
)


class PortableMemoryRecord(BaseModel):
    """Normalized memory record produced by :func:`parse_portable_memories`."""

    content: str
    epistemic_source: EpistemicSource = "user_stated"
    confidence: float = Field(default=_DEFAULT_IMPORT_CONFIDENCE, ge=0.0, le=1.0)
    memory_type: MemoryType = MemoryType.FACTUAL
    entity: str | None = None
    attribute: str | None = None
    action_relevant: bool | None = None
    confirmed: bool = False
    created_at: datetime | None = None
    expires_at: datetime | None = None
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    source_format: DetectedFormat | None = None
    source_id: str | None = None
    session_id: str | None = None


class ParsedMemoryBundle(BaseModel):
    """Result of parsing a portable memory payload."""

    schema_version: str = CMF_SCHEMA_VERSION
    format_detected: DetectedFormat
    records: list[PortableMemoryRecord] = Field(default_factory=list)
    skipped: int = 0


class ImportReport(BaseModel):
    """Summary returned by :func:`import_memories`."""

    schema_version: str = CMF_SCHEMA_VERSION
    format_detected: DetectedFormat
    imported: int
    skipped: int
    dry_run: bool
    user_id: str | None = None
    memory_ids: list[str] = Field(default_factory=list)
    records: list[PortableMemoryRecord] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Normalization & validation helpers
# --------------------------------------------------------------------------- #


def _normalize_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())


def _optional_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _validate_default_source(default_source: str) -> EpistemicSource:
    if default_source not in _VALID_EPISTEMIC_SOURCES:
        raise ValueError(
            f"Unsupported default_source {default_source!r}; expected one of "
            f"{sorted(_VALID_EPISTEMIC_SOURCES)}"
        )
    return cast("EpistemicSource", default_source)


def _parse_epistemic_source(
    value: Any,
    default: EpistemicSource,
) -> EpistemicSource:
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned in _VALID_EPISTEMIC_SOURCES:
            return cast("EpistemicSource", cleaned)
    raise ValueError(
        f"Unsupported epistemic_source {value!r}; expected one of "
        f"{sorted(_VALID_EPISTEMIC_SOURCES)}"
    )


def _parse_confidence(
    value: Any,
    default: float = _DEFAULT_IMPORT_CONFIDENCE,
) -> float:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"Invalid confidence value: {value!r}")
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(f"Invalid confidence value: {value!r}") from exc
    if not math.isfinite(parsed) or parsed < 0.0 or parsed > 1.0:
        raise ValueError(f"Confidence must be between 0.0 and 1.0, got {parsed!r}")
    return parsed


def _parse_timestamp(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        ts = float(value)
        if not math.isfinite(ts):
            return None
        # Support millisecond epoch timestamps from JS-based exporters.
        if abs(ts) > 1e12:
            ts /= 1000.0
        try:
            return datetime.fromtimestamp(ts, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        if raw.endswith("Z") or raw.endswith("z"):
            raw = raw[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError:
            return None
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    return None


def _parse_memory_type(value: Any) -> MemoryType:
    if isinstance(value, MemoryType):
        return value
    if not isinstance(value, str) or not value.strip():
        return MemoryType.FACTUAL
    lowered = value.strip().lower()
    if lowered in {"factual", "relation"}:
        return MemoryType.FACTUAL
    if lowered == "experiential":
        return MemoryType.EXPERIENTIAL
    if lowered == "working":
        return MemoryType.WORKING
    raise ValueError(f"Unsupported memory kind/type: {value!r}")


def _parse_tags(value: Any) -> list[str]:
    if value is None:
        return []
    raw_items: list[str]
    if isinstance(value, str):
        raw_items = [part.strip() for part in value.split(",")]
    elif isinstance(value, list):
        raw_items = [str(part).strip() for part in value if isinstance(part, (str, int, float))]
    else:
        return []
    seen: set[str] = set()
    tags: list[str] = []
    for tag in raw_items:
        if tag and tag not in seen:
            seen.add(tag)
            tags.append(tag)
    return tags


def _try_parse_jsonl(text: str) -> list[dict[str, Any]] | None:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    parsed: list[dict[str, Any]] = []
    for line in lines:
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            return None
        if not isinstance(obj, dict):
            return None
        parsed.append(obj)
    return parsed


def _is_cmf_dict(obj: dict[str, Any]) -> bool:
    if obj.get("schema") == CMF_SCHEMA_VERSION:
        return True
    if "epistemic_source" in obj:
        return True
    kind = obj.get("kind")
    return isinstance(kind, str) and kind.lower() in {
        "factual",
        "working",
        "experiential",
        "relation",
    }


def _is_claude_dict(obj: dict[str, Any]) -> bool:
    return any(
        key in obj
        for key in (
            "conversations_memory",
            "project_memories",
            "userMemories",
            "user_memories",
        )
    )


def _is_mem0_dict(obj: dict[str, Any]) -> bool:
    if "memory" not in obj:
        return False
    return any(
        key in obj
        for key in ("hash", "user_id", "agent_id", "run_id", "categories", "score")
    )


def _detect_from_list(items: list[Any]) -> DetectedFormat:
    if not items:
        return "cmf_v1"
    if all(isinstance(item, str) for item in items):
        return "chatgpt"
    dicts = [item for item in items if isinstance(item, dict)]
    if not dicts:
        return "chatgpt"
    if any(_is_cmf_dict(item) for item in dicts):
        return "cmf_v1"
    if any(_is_claude_dict(item) for item in dicts):
        return "claude"
    if any(_is_mem0_dict(item) for item in dicts):
        return "mem0"
    if any("memory" in item and "content" not in item and "text" not in item for item in dicts):
        return "mem0"
    return "chatgpt"


def _detect_from_dict(obj: dict[str, Any]) -> DetectedFormat:
    if obj.get("schema") == CMF_SCHEMA_VERSION:
        return "cmf_v1"
    if isinstance(obj.get("jsonl"), str):
        return "cmf_v1"
    if _is_claude_dict(obj):
        return "claude"
    if isinstance(obj.get("records"), list):
        return "cmf_v1"
    if isinstance(obj.get("results"), list):
        inner = obj["results"]
        if any(isinstance(item, dict) and _is_cmf_dict(item) for item in inner):
            return "cmf_v1"
        return "mem0"
    if "memories" in obj:
        memories = obj["memories"]
        if isinstance(memories, list):
            if not memories:
                return "chatgpt"
            if any(isinstance(item, dict) and _is_cmf_dict(item) for item in memories):
                return "cmf_v1"
            if any(isinstance(item, dict) and _is_claude_dict(item) for item in memories):
                return "claude"
            if any(isinstance(item, dict) and _is_mem0_dict(item) for item in memories):
                return "mem0"
            return "chatgpt"
        if isinstance(memories, str):
            return "claude" if _CLAUDE_XML_MARKER_RE.search(memories) else "markdown"
    if isinstance(obj.get("items"), list):
        return _detect_from_list(obj["items"])
    if _is_cmf_dict(obj):
        return "cmf_v1"
    if _is_mem0_dict(obj):
        return "mem0"
    if "markdown" in obj and isinstance(obj["markdown"], str):
        return "markdown"
    if "memory" in obj and "content" not in obj and "text" not in obj:
        return "mem0"
    return "chatgpt"


def detect_portable_format(
    payload: str | dict[str, Any] | list[Any],
) -> DetectedFormat:
    """Heuristically detect the portable memory format of ``payload``."""
    if isinstance(payload, dict):
        return _detect_from_dict(payload)
    if isinstance(payload, list):
        return _detect_from_list(payload)
    if not isinstance(payload, str):
        raise ValueError(f"Unsupported payload type: {type(payload).__name__}")

    text = payload.lstrip("\ufeff").strip()
    if not text:
        raise ValueError("Import payload is empty")

    if _CLAUDE_XML_MARKER_RE.search(text):
        return "claude"

    try:
        parsed_json = json.loads(text)
    except json.JSONDecodeError:
        jsonl = _try_parse_jsonl(text)
        if jsonl is not None:
            return _detect_from_list(jsonl)
        return "markdown"

    if isinstance(parsed_json, dict):
        return _detect_from_dict(parsed_json)
    if isinstance(parsed_json, list):
        return _detect_from_list(parsed_json)
    raise ValueError("JSON payload must be an object, array, or JSONL document")


def _deduplicate_records(
    records: list[PortableMemoryRecord],
) -> tuple[list[PortableMemoryRecord], int]:
    seen: set[tuple[str, str | None, str | None, str]] = set()
    unique: list[PortableMemoryRecord] = []
    duplicates = 0
    for rec in records:
        key = (
            rec.content.casefold(),
            rec.entity.casefold() if rec.entity else None,
            rec.attribute.casefold() if rec.attribute else None,
            rec.memory_type.value,
        )
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        unique.append(rec)
    return unique, duplicates


# --------------------------------------------------------------------------- #
# Format parsers
# --------------------------------------------------------------------------- #


def _parse_cmf_v1(
    payload: str | dict[str, Any] | list[Any],
    default_source: EpistemicSource,
) -> ParsedMemoryBundle:
    raw_records: list[Any]
    if isinstance(payload, str):
        text = payload.lstrip("\ufeff").strip()
        if not text:
            raise ValueError("cmf_v1 payload is empty")
        try:
            loaded = json.loads(text)
        except json.JSONDecodeError:
            jsonl = _try_parse_jsonl(text)
            if jsonl is None:
                raise ValueError("cmf_v1 payload must be valid JSON or JSONL") from None
            raw_records = jsonl
        else:
            return _parse_cmf_v1(loaded, default_source)
    elif isinstance(payload, dict):
        schema = payload.get("schema")
        if schema is not None and schema != CMF_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported cmf_v1 schema {schema!r}; expected {CMF_SCHEMA_VERSION!r}"
            )
        if isinstance(payload.get("jsonl"), str):
            jsonl = _try_parse_jsonl(payload["jsonl"])
            if jsonl is None:
                raise ValueError("cmf_v1 'jsonl' field is not valid JSONL")
            raw_records = jsonl
        elif isinstance(payload.get("records"), list):
            raw_records = payload["records"]
        elif isinstance(payload.get("memories"), list):
            raw_records = payload["memories"]
        elif "content" in payload or "subject_entity" in payload:
            raw_records = [payload]
        else:
            raise ValueError(
                "cmf_v1 object must contain 'records', 'memories', 'jsonl', or 'content'"
            )
    elif isinstance(payload, list):
        raw_records = payload
    else:
        raise ValueError("cmf_v1 payload must be a JSON object, array, or JSONL string")

    parsed: list[PortableMemoryRecord] = []
    skipped = 0
    for entry in raw_records:
        if not isinstance(entry, dict):
            skipped += 1
            continue
        rec_schema = entry.get("schema")
        if rec_schema is not None and rec_schema != CMF_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported cmf_v1 record schema {rec_schema!r}; "
                f"expected {CMF_SCHEMA_VERSION!r}"
            )
        content = _normalize_text(entry.get("content"))
        if not content and str(entry.get("kind", "")).lower() == "relation":
            subj = _optional_str(entry.get("subject_entity"))
            rel = _optional_str(entry.get("relation"))
            obj = _optional_str(entry.get("object_entity"))
            if subj and rel and obj:
                content = f"{subj} {rel} {obj}"
        if not content:
            skipped += 1
            continue

        raw_kind = entry.get("kind") or entry.get("memory_type")
        memory_type = _parse_memory_type(raw_kind)
        epistemic_source = _parse_epistemic_source(
            entry.get("epistemic_source"),
            default_source,
        )
        confidence = _parse_confidence(entry.get("confidence"))
        entity = _optional_str(entry.get("entity") or entry.get("entity_key"))
        attribute = _optional_str(entry.get("attribute") or entry.get("attribute_key"))

        raw_action = entry.get("action_relevant")
        action_relevant: bool | None = (
            bool(raw_action) if raw_action is not None else None
        )
        confirmed = bool(entry.get("confirmed", False))
        created_at = _parse_timestamp(entry.get("created_at") or entry.get("event_time"))
        expires_at = _parse_timestamp(entry.get("expires_at") or entry.get("valid_until"))
        tags = _parse_tags(entry.get("tags"))
        raw_meta = entry.get("metadata")
        metadata: dict[str, Any] = dict(raw_meta) if isinstance(raw_meta, dict) else {}
        if str(entry.get("kind", "")).lower() == "relation":
            for rel_key in ("subject_entity", "relation", "object_entity"):
                if entry.get(rel_key) is not None:
                    metadata.setdefault(rel_key, entry[rel_key])
        if entry.get("block_key") is not None:
            metadata.setdefault("block_key", entry["block_key"])
        if entry.get("pinned") is not None:
            metadata.setdefault("pinned", bool(entry["pinned"]))

        parsed.append(
            PortableMemoryRecord(
                content=content,
                epistemic_source=epistemic_source,
                confidence=confidence,
                memory_type=memory_type,
                entity=entity,
                attribute=attribute,
                action_relevant=action_relevant,
                confirmed=confirmed,
                created_at=created_at,
                expires_at=expires_at,
                tags=tags,
                metadata=metadata,
                source_format="cmf_v1",
                source_id=_optional_str(entry.get("id")),
                session_id=_optional_str(entry.get("session_id")),
            )
        )

    unique, duplicates = _deduplicate_records(parsed)
    return ParsedMemoryBundle(
        format_detected="cmf_v1",
        records=unique,
        skipped=skipped + duplicates,
    )


def _parse_chatgpt(
    payload: str | dict[str, Any] | list[Any],
    default_source: EpistemicSource,
) -> ParsedMemoryBundle:
    loaded: Any
    if isinstance(payload, str):
        text = payload.lstrip("\ufeff").strip()
        if not text:
            raise ValueError("chatgpt payload is empty")
        try:
            loaded = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError("chatgpt payload must be valid JSON") from exc
    else:
        loaded = payload

    raw_items: list[Any]
    if isinstance(loaded, list):
        raw_items = loaded
    elif isinstance(loaded, dict):
        if isinstance(loaded.get("memories"), list):
            raw_items = loaded["memories"]
        elif isinstance(loaded.get("items"), list):
            raw_items = loaded["items"]
        elif isinstance(loaded.get("data"), list):
            raw_items = loaded["data"]
        elif any(key in loaded for key in ("content", "text", "memory", "value")):
            raw_items = [loaded]
        else:
            raise ValueError(
                "chatgpt JSON object must contain 'memories', 'items', 'data', or a memory entry"
            )
    else:
        raise ValueError("chatgpt payload must be a JSON object or array")

    parsed: list[PortableMemoryRecord] = []
    skipped = 0
    for entry in raw_items:
        if isinstance(entry, str):
            content = _normalize_text(entry)
            if not content:
                skipped += 1
                continue
            parsed.append(
                PortableMemoryRecord(
                    content=content,
                    epistemic_source=default_source,
                    source_format="chatgpt",
                )
            )
            continue

        if not isinstance(entry, dict):
            skipped += 1
            continue

        content = _normalize_text(
            entry.get("content")
            or entry.get("text")
            or entry.get("memory")
            or entry.get("value")
        )
        if not content:
            skipped += 1
            continue

        created_at = _parse_timestamp(
            entry.get("created_at")
            or entry.get("updated_at")
            or entry.get("timestamp")
            or entry.get("created")
        )
        raw_meta = entry.get("metadata")
        metadata: dict[str, Any] = dict(raw_meta) if isinstance(raw_meta, dict) else {}
        title = _optional_str(entry.get("title"))
        if title:
            metadata.setdefault("title", title)
        tags = _parse_tags(entry.get("tags") or entry.get("categories"))

        parsed.append(
            PortableMemoryRecord(
                content=content,
                epistemic_source=default_source,
                created_at=created_at,
                tags=tags,
                metadata=metadata,
                source_format="chatgpt",
                source_id=_optional_str(entry.get("id")),
            )
        )

    unique, duplicates = _deduplicate_records(parsed)
    return ParsedMemoryBundle(
        format_detected="chatgpt",
        records=unique,
        skipped=skipped + duplicates,
    )


def _extract_claude_text_lines(
    text: str,
    default_source: EpistemicSource,
    *,
    extra_metadata: dict[str, Any] | None = None,
    extra_tags: list[str] | None = None,
) -> list[PortableMemoryRecord]:
    md_bundle = _parse_markdown(text, default_source)
    records: list[PortableMemoryRecord] = []
    for rec in md_bundle.records:
        merged_meta = {**rec.metadata, **(extra_metadata or {})}
        merged_tags = _parse_tags([*rec.tags, *(extra_tags or [])])
        records.append(
            rec.model_copy(
                update={
                    "source_format": "claude",
                    "metadata": merged_meta,
                    "tags": merged_tags,
                }
            )
        )
    return records


def _parse_claude_dict(
    obj: dict[str, Any],
    default_source: EpistemicSource,
) -> tuple[list[PortableMemoryRecord], int]:
    records: list[PortableMemoryRecord] = []
    skipped = 0

    conv_mem = obj.get("conversations_memory")
    if isinstance(conv_mem, str) and conv_mem.strip():
        records.extend(
            _extract_claude_text_lines(
                conv_mem,
                default_source,
                extra_metadata={"claude_scope": "conversations_memory"},
            )
        )
    elif isinstance(conv_mem, list):
        for item in conv_mem:
            content = _normalize_text(
                item if isinstance(item, str) else (item.get("content") or item.get("text"))
                if isinstance(item, dict)
                else None
            )
            if not content:
                skipped += 1
                continue
            records.append(
                PortableMemoryRecord(
                    content=content,
                    epistemic_source=default_source,
                    metadata={"claude_scope": "conversations_memory"},
                    source_format="claude",
                )
            )

    proj_mems = obj.get("project_memories")
    if isinstance(proj_mems, dict):
        for project_id, value in proj_mems.items():
            pid = str(project_id).strip()
            if isinstance(value, str) and value.strip():
                records.extend(
                    _extract_claude_text_lines(
                        value,
                        default_source,
                        extra_metadata={
                            "claude_scope": "project_memories",
                            "project_id": pid,
                        },
                        extra_tags=[f"project:{pid}"] if pid else [],
                    )
                )
            elif isinstance(value, list):
                for item in value:
                    content = _normalize_text(
                        item if isinstance(item, str) else None
                    )
                    if not content:
                        skipped += 1
                        continue
                    records.append(
                        PortableMemoryRecord(
                            content=content,
                            epistemic_source=default_source,
                            tags=[f"project:{pid}"] if pid else [],
                            metadata={
                                "claude_scope": "project_memories",
                                "project_id": pid,
                            },
                            source_format="claude",
                        )
                    )

    for list_key in ("userMemories", "user_memories", "memories"):
        raw_list = obj.get(list_key)
        if isinstance(raw_list, list):
            for entry in raw_list:
                if isinstance(entry, str):
                    content = _normalize_text(entry)
                    if not content:
                        skipped += 1
                        continue
                    records.append(
                        PortableMemoryRecord(
                            content=content,
                            epistemic_source=default_source,
                            source_format="claude",
                        )
                    )
                elif isinstance(entry, dict):
                    if "conversations_memory" in entry or "project_memories" in entry:
                        sub_recs, sub_skipped = _parse_claude_dict(entry, default_source)
                        records.extend(sub_recs)
                        skipped += sub_skipped
                        continue
                    content = _normalize_text(
                        entry.get("content")
                        or entry.get("text")
                        or entry.get("memory")
                    )
                    if not content:
                        skipped += 1
                        continue
                    records.append(
                        PortableMemoryRecord(
                            content=content,
                            epistemic_source=default_source,
                            created_at=_parse_timestamp(
                                entry.get("created_at") or entry.get("updated_at")
                            ),
                            source_format="claude",
                            source_id=_optional_str(entry.get("id")),
                        )
                    )
        elif isinstance(raw_list, str) and raw_list.strip():
            sub_bundle = _parse_claude(raw_list, default_source)
            records.extend(sub_bundle.records)
            skipped += sub_bundle.skipped

    return records, skipped


def _parse_claude(
    payload: str | dict[str, Any] | list[Any],
    default_source: EpistemicSource,
) -> ParsedMemoryBundle:
    records: list[PortableMemoryRecord] = []
    skipped = 0

    if isinstance(payload, str):
        text = payload.lstrip("\ufeff").strip()
        if not text:
            raise ValueError("claude payload is empty")

        # 1. XML-tagged Claude memory export (<userMemories><memory>...</memory></userMemories>).
        if _CLAUDE_XML_MARKER_RE.search(text):
            tag_matches = _CLAUDE_TAG_ITEM_RE.findall(text)
            if tag_matches:
                for raw_match in tag_matches:
                    content = _normalize_text(html.unescape(raw_match))
                    if not content:
                        skipped += 1
                        continue
                    records.append(
                        PortableMemoryRecord(
                            content=content,
                            epistemic_source=default_source,
                            source_format="claude",
                        )
                    )
            else:
                wrapper_matches = _CLAUDE_WRAPPER_RE.findall(text)
                body = "\n".join(wrapper_matches) if wrapper_matches else text
                records.extend(
                    _extract_claude_text_lines(html.unescape(body), default_source)
                )
            unique, duplicates = _deduplicate_records(records)
            return ParsedMemoryBundle(
                format_detected="claude",
                records=unique,
                skipped=skipped + duplicates,
            )

        # 2. JSON Claude export.
        try:
            loaded = json.loads(text)
        except json.JSONDecodeError:
            # Plain/Markdown text explicitly requested as Claude format.
            records.extend(_extract_claude_text_lines(text, default_source))
            unique, duplicates = _deduplicate_records(records)
            return ParsedMemoryBundle(
                format_detected="claude",
                records=unique,
                skipped=skipped + duplicates,
            )
        return _parse_claude(loaded, default_source)

    if isinstance(payload, dict):
        sub_recs, sub_skipped = _parse_claude_dict(payload, default_source)
        records.extend(sub_recs)
        skipped += sub_skipped
    elif isinstance(payload, list):
        for entry in payload:
            if isinstance(entry, str):
                content = _normalize_text(entry)
                if not content:
                    skipped += 1
                    continue
                records.append(
                    PortableMemoryRecord(
                        content=content,
                        epistemic_source=default_source,
                        source_format="claude",
                    )
                )
            elif isinstance(entry, dict):
                if _is_claude_dict(entry):
                    sub_recs, sub_skipped = _parse_claude_dict(entry, default_source)
                    records.extend(sub_recs)
                    skipped += sub_skipped
                else:
                    content = _normalize_text(
                        entry.get("content")
                        or entry.get("text")
                        or entry.get("memory")
                    )
                    if not content:
                        skipped += 1
                        continue
                    records.append(
                        PortableMemoryRecord(
                            content=content,
                            epistemic_source=default_source,
                            created_at=_parse_timestamp(entry.get("created_at")),
                            source_format="claude",
                            source_id=_optional_str(entry.get("id")),
                        )
                    )
            else:
                skipped += 1
    else:
        raise ValueError("claude payload must be XML text, JSON object, or JSON array")

    unique, duplicates = _deduplicate_records(records)
    return ParsedMemoryBundle(
        format_detected="claude",
        records=unique,
        skipped=skipped + duplicates,
    )


def _parse_mem0(
    payload: str | dict[str, Any] | list[Any],
    default_source: EpistemicSource,
) -> ParsedMemoryBundle:
    loaded: Any
    if isinstance(payload, str):
        text = payload.lstrip("\ufeff").strip()
        if not text:
            raise ValueError("mem0 payload is empty")
        try:
            loaded = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError("mem0 payload must be valid JSON") from exc
    else:
        loaded = payload

    raw_items: list[Any]
    if isinstance(loaded, list):
        raw_items = loaded
    elif isinstance(loaded, dict):
        if isinstance(loaded.get("results"), list):
            raw_items = loaded["results"]
        elif isinstance(loaded.get("memories"), list):
            raw_items = loaded["memories"]
        elif isinstance(loaded.get("data"), list):
            raw_items = loaded["data"]
        elif any(key in loaded for key in ("memory", "content", "text")):
            raw_items = [loaded]
        else:
            raise ValueError(
                "mem0 JSON object must contain 'results', 'memories', 'data', or 'memory'"
            )
    else:
        raise ValueError("mem0 payload must be a JSON object or array")

    parsed: list[PortableMemoryRecord] = []
    skipped = 0
    for entry in raw_items:
        if not isinstance(entry, dict):
            skipped += 1
            continue
        content = _normalize_text(
            entry.get("memory") or entry.get("content") or entry.get("text")
        )
        if not content:
            skipped += 1
            continue
        raw_meta = entry.get("metadata")
        metadata: dict[str, Any] = dict(raw_meta) if isinstance(raw_meta, dict) else {}
        if entry.get("hash") is not None:
            metadata.setdefault("mem0_hash", str(entry["hash"]))
        tags = _parse_tags(entry.get("categories") or entry.get("tags"))
        created_at = _parse_timestamp(entry.get("created_at") or entry.get("updated_at"))
        parsed.append(
            PortableMemoryRecord(
                content=content,
                epistemic_source=default_source,
                created_at=created_at,
                tags=tags,
                metadata=metadata,
                source_format="mem0",
                source_id=_optional_str(entry.get("id")),
            )
        )

    unique, duplicates = _deduplicate_records(parsed)
    return ParsedMemoryBundle(
        format_detected="mem0",
        records=unique,
        skipped=skipped + duplicates,
    )


def _parse_markdown(
    payload: str | dict[str, Any] | list[Any],
    default_source: EpistemicSource,
) -> ParsedMemoryBundle:
    text: str
    if isinstance(payload, dict) and isinstance(payload.get("markdown"), str):
        text = payload["markdown"]
    elif isinstance(payload, str):
        text = payload
    else:
        raise ValueError("markdown payload must be a string")

    cleaned = text.lstrip("\ufeff")
    if not cleaned.strip():
        raise ValueError("markdown payload is empty")

    cleaned = _YAML_FRONTMATTER_RE.sub("", cleaned, count=1)
    cleaned = _HTML_COMMENT_RE.sub("", cleaned)

    bullet_records: list[PortableMemoryRecord] = []
    fallback_lines: list[tuple[str, MemoryType, str | None]] = []
    current_type = MemoryType.FACTUAL
    current_section: str | None = None
    in_code_fence = False

    for raw_line in cleaned.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_code_fence = not in_code_fence
            continue
        if in_code_fence or not stripped or _HRULE_RE.match(stripped):
            continue

        heading_match = _HEADING_RE.match(raw_line)
        if heading_match:
            heading_text = _normalize_text(heading_match.group(2))
            lowered_heading = heading_text.lower()
            if lowered_heading in _SECTION_MEMORY_TYPES:
                current_type = _SECTION_MEMORY_TYPES[lowered_heading]
                current_section = None
            elif lowered_heading in _GENERIC_HEADINGS:
                current_section = None
            else:
                current_section = heading_text
            continue

        if stripped.startswith(">"):
            continue

        bullet_match = _BULLET_RE.match(raw_line)
        if bullet_match:
            content = _normalize_text(bullet_match.group(1))
            if not content:
                continue
            metadata: dict[str, Any] = {}
            if current_section:
                metadata["section"] = current_section
            bullet_records.append(
                PortableMemoryRecord(
                    content=content,
                    epistemic_source=default_source,
                    memory_type=current_type,
                    metadata=metadata,
                    source_format="markdown",
                )
            )
            continue

        plain = _normalize_text(stripped)
        if plain:
            fallback_lines.append((plain, current_type, current_section))

    records = bullet_records
    if not records and fallback_lines:
        records = [
            PortableMemoryRecord(
                content=line,
                epistemic_source=default_source,
                memory_type=mtype,
                metadata={"section": sec} if sec else {},
                source_format="markdown",
            )
            for line, mtype, sec in fallback_lines
        ]

    unique, duplicates = _deduplicate_records(records)
    return ParsedMemoryBundle(
        format_detected="markdown",
        records=unique,
        skipped=duplicates,
    )


# --------------------------------------------------------------------------- #
# Public parse & export functions
# --------------------------------------------------------------------------- #


def parse_portable_memories(
    payload: str | dict[str, Any] | list[Any],
    *,
    fmt: ImportFormat = "auto",
    default_source: EpistemicSource = "user_stated",
) -> ParsedMemoryBundle:
    """Parse a portable memory payload into normalized, deduplicated records.

    Args:
        payload: Raw JSONL/JSON/XML/Markdown string or already-parsed JSON
            ``dict`` / ``list``.
        fmt: Source format — ``"auto"``, ``"cmf_v1"``, ``"chatgpt"``,
            ``"claude"``, ``"mem0"``, or ``"markdown"``.
        default_source: Epistemic source assigned when the input format does
            not carry per-record provenance.

    Returns:
        A :class:`ParsedMemoryBundle` with detected format, deduplicated
        records, and count of skipped empty/duplicate entries.
    """
    if fmt not in SUPPORTED_IMPORT_FORMATS:
        raise ValueError(
            f"Unsupported import format {fmt!r}; expected one of "
            f"{list(SUPPORTED_IMPORT_FORMATS)}"
        )
    validated_source = _validate_default_source(default_source)
    resolved: DetectedFormat = (
        detect_portable_format(payload) if fmt == "auto" else fmt
    )
    if resolved == "cmf_v1":
        return _parse_cmf_v1(payload, validated_source)
    if resolved == "chatgpt":
        return _parse_chatgpt(payload, validated_source)
    if resolved == "claude":
        return _parse_claude(payload, validated_source)
    if resolved == "mem0":
        return _parse_mem0(payload, validated_source)
    return _parse_markdown(payload, validated_source)


def _iso_utc(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    normalized = (
        dt.replace(tzinfo=timezone.utc)
        if dt.tzinfo is None
        else dt.astimezone(timezone.utc)
    )
    return normalized.isoformat()


def _item_to_cmf_record(item: MemoryItem | PortableMemoryRecord) -> dict[str, Any]:
    if isinstance(item, MemoryItem):
        kind = item.memory_type.value.lower()
        created_iso = _iso_utc(item.event_time or item.created_at) or ""
        expires_iso = _iso_utc(item.valid_until)
        record: dict[str, Any] = {
            "schema": CMF_SCHEMA_VERSION,
            "kind": kind,
            "id": item.id,
            "content": item.content,
            "epistemic_source": item.epistemic_source,
            "confidence": round(float(item.confidence), 6),
            "entity": item.entity_key,
            "attribute": item.attribute_key,
            "action_relevant": bool(item.action_relevant),
            "confirmed": bool(item.confirmed),
            "created_at": created_iso,
            "expires_at": expires_iso,
        }
        if item.session_id is not None:
            record["session_id"] = item.session_id
        return record

    kind = item.memory_type.value.lower()
    created_iso = _iso_utc(item.created_at) or ""
    expires_iso = _iso_utc(item.expires_at)
    record = {
        "schema": CMF_SCHEMA_VERSION,
        "kind": kind,
        "id": item.source_id or "",
        "content": item.content,
        "epistemic_source": item.epistemic_source,
        "confidence": round(float(item.confidence), 6),
        "entity": item.entity,
        "attribute": item.attribute,
        "action_relevant": (
            bool(item.action_relevant) if item.action_relevant is not None else False
        ),
        "confirmed": bool(item.confirmed),
        "created_at": created_iso,
        "expires_at": expires_iso,
    }
    if item.session_id is not None:
        record["session_id"] = item.session_id
    return record


def export_portable_memories(
    items: Iterable[MemoryItem | PortableMemoryRecord],
    *,
    fmt: ExportFormat = "cmf_v1",
) -> str:
    """Serialize memories into deterministic ``cmf/v1`` JSONL or ``MEMORY.md``.

    Args:
        items: Iterable of :class:`~contextdb.core.models.MemoryItem` or
            :class:`PortableMemoryRecord`.
        fmt: ``"cmf_v1"`` (JSONL) or ``"markdown"`` (portable ``MEMORY.md``).

    Returns:
        Deterministic serialized string.
    """
    if fmt not in SUPPORTED_EXPORT_FORMATS:
        raise ValueError(
            f"Unsupported export format {fmt!r}; expected one of "
            f"{list(SUPPORTED_EXPORT_FORMATS)}"
        )

    records = [_item_to_cmf_record(item) for item in items]
    records.sort(
        key=lambda rec: (
            str(rec.get("created_at") or ""),
            str(rec.get("kind") or ""),
            str(rec.get("id") or ""),
            str(rec.get("content") or ""),
        )
    )

    if fmt == "cmf_v1":
        if not records:
            return ""
        return "\n".join(json.dumps(rec, ensure_ascii=False) for rec in records) + "\n"

    # Markdown (MEMORY.md)
    lines: list[str] = [
        f"<!-- schema: {CMF_SCHEMA_VERSION} -->",
        "# Agent Memory",
    ]
    grouped: dict[str, list[dict[str, Any]]] = {
        "factual": [],
        "experiential": [],
        "working": [],
    }
    for rec in records:
        kind = str(rec.get("kind") or "factual").lower()
        grouped.setdefault(kind, []).append(rec)

    section_titles = (
        ("factual", "Factual"),
        ("experiential", "Experiential"),
        ("working", "Working"),
    )
    for key, title in section_titles:
        bucket = grouped.get(key) or []
        if not bucket:
            continue
        lines.append("")
        lines.append(f"## {title}")
        lines.append("")
        for rec in bucket:
            text = _normalize_text(rec["content"])
            lines.append(f"- {text}")

    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Async local ContextDB helpers
# --------------------------------------------------------------------------- #


async def import_memories(
    db: ContextDB,
    payload: str | dict[str, Any] | list[Any],
    *,
    user_id: str | None = "default",
    fmt: ImportFormat = "auto",
    default_source: EpistemicSource = "user_stated",
    dry_run: bool = False,
) -> ImportReport:
    """Parse and import portable memories into a local :class:`ContextDB`.

    When ``dry_run=True``, parses and validates the payload without writing
    any rows to the database (``imported == 0`` and ``memory_ids == []``).
    """
    effective_user = db._resolve_user(user_id)
    bundle = parse_portable_memories(
        payload,
        fmt=fmt,
        default_source=default_source,
    )
    if dry_run:
        return ImportReport(
            format_detected=bundle.format_detected,
            imported=0,
            skipped=bundle.skipped,
            dry_run=True,
            user_id=effective_user,
            memory_ids=[],
            records=bundle.records,
        )

    await db._ensure_init()
    store = db._require_store()
    memory_ids: list[str] = []

    for rec in bundle.records:
        metadata = dict(rec.metadata)
        metadata.setdefault("import_format", bundle.format_detected)
        if rec.source_id is not None:
            metadata.setdefault("import_source_id", rec.source_id)

        stored = await db.add(
            content=rec.content,
            memory_type=rec.memory_type,
            metadata=metadata,
            event_time=rec.created_at,
            source=f"import:{bundle.format_detected}",
            epistemic_source=rec.epistemic_source,
            confidence=rec.confidence,
            action_relevant=rec.action_relevant,
            entity_key=rec.entity,
            attribute_key=rec.attribute,
            user_id=effective_user,
        )

        patch: dict[str, object] = {}
        if rec.tags:
            patch["tags"] = list(rec.tags)
        if rec.expires_at is not None:
            patch["valid_until"] = rec.expires_at
        if rec.session_id is not None:
            patch["session_id"] = rec.session_id
        if patch:
            stored = await store.update(stored.id, **patch)

        if rec.confirmed and not stored.injection_suspect:
            stored = await db.confirm(stored.id, user_id=effective_user)

        memory_ids.append(stored.id)

    return ImportReport(
        format_detected=bundle.format_detected,
        imported=len(memory_ids),
        skipped=bundle.skipped,
        dry_run=False,
        user_id=effective_user,
        memory_ids=memory_ids,
        records=bundle.records,
    )


async def export_memories(
    db: ContextDB,
    *,
    user_id: str | None = "default",
    fmt: ExportFormat = "cmf_v1",
    include_archived: bool = False,
) -> str:
    """Export scoped memories from a local :class:`ContextDB`.

    By default exports currently valid, non-superseded ``ACTIVE`` memories.
    Set ``include_archived=True`` to include ``ARCHIVED`` and superseded
    history (soft-deleted rows are never exported).
    """
    if fmt not in SUPPORTED_EXPORT_FORMATS:
        raise ValueError(
            f"Unsupported export format {fmt!r}; expected one of "
            f"{list(SUPPORTED_EXPORT_FORMATS)}"
        )

    effective_user = db._resolve_user(user_id)
    await db._ensure_init()
    store = db._require_store()
    now = db.clock()

    items: list[MemoryItem] = []
    query_status = None if include_archived else MemoryStatus.ACTIVE
    async for item in store.iter_memories(
        user_id=effective_user,
        status=query_status,
        batch_size=500,
    ):
        if item.status == MemoryStatus.DELETED:
            continue
        if not include_archived and (
            item.superseded_by is not None or not item.is_valid_at(now)
        ):
            continue
        items.append(item)

    return export_portable_memories(items, fmt=fmt)


__all__ = [
    "CMF_SCHEMA_VERSION",
    "DetectedFormat",
    "ExportFormat",
    "ImportFormat",
    "ImportReport",
    "ParsedMemoryBundle",
    "PortableMemoryRecord",
    "SUPPORTED_EXPORT_FORMATS",
    "SUPPORTED_IMPORT_FORMATS",
    "detect_portable_format",
    "export_memories",
    "export_portable_memories",
    "import_memories",
    "parse_portable_memories",
]
