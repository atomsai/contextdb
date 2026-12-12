"""Tiny command-line interface for ContextDB.

The CLI is intentionally minimal — enough to add/search/stats/export/import
from a shell, but not a replacement for the Python SDK. We use argparse
rather than click/typer so the library doesn't grow another dependency.

Usage:
    contextdb add "My birthday is March 5"
    contextdb search "when is my birthday"
    contextdb stats
    contextdb import memories.json --db ./contextdb.db --from auto --user-id default
    contextdb export --db ./contextdb.db --format cmf_v1 --user-id default -o out.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from contextdb import init
from contextdb.core.models import MemoryType
from contextdb.portability import (
    SUPPORTED_EXPORT_FORMATS,
    SUPPORTED_IMPORT_FORMATS,
    export_memories,
    import_memories,
)


def _db_arg_to_storage_url(db_arg: str) -> str:
    if "://" in db_arg:
        return db_arg
    if db_arg == ":memory:":
        return "sqlite:///:memory:"
    return f"sqlite:///{Path(db_arg)}"


def _portability_client_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    db_arg: str | None = getattr(args, "db", None)
    if db_arg:
        kwargs["storage_url"] = _db_arg_to_storage_url(db_arg)
    elif args.storage_url:
        kwargs["storage_url"] = args.storage_url

    embedding_model: str | None = getattr(args, "embedding_model", None)
    if embedding_model:
        kwargs["embedding_model"] = embedding_model
        if embedding_model in {"mock", "test"}:
            kwargs["embedding_dim"] = 32
    else:
        has_embedding_config = bool(
            os.environ.get("CONTEXTDB_EMBEDDING_MODEL")
            or os.environ.get("CONTEXTDB_EMBEDDING_API_KEY")
            or os.environ.get("CONTEXTDB_EMBEDDING_BASE_URL")
            or os.environ.get("CONTEXTDB_LLM_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
        )
        if not has_embedding_config:
            # Offline single-node default: no network calls or API keys required.
            kwargs["embedding_model"] = "mock"
            kwargs["embedding_dim"] = 32

    if not (
        os.environ.get("CONTEXTDB_LLM_API_KEY")
        or os.environ.get("CONTEXTDB_LLM_BASE_URL")
        or os.environ.get("OPENAI_API_KEY")
    ):
        kwargs["llm_model"] = "mock"
        kwargs["enable_entity_graph"] = False

    return kwargs


def _resolve_portability_user_id(args: argparse.Namespace) -> str:
    sub_user: str | None = getattr(args, "sub_user_id", None)
    if sub_user is not None:
        return sub_user
    if args.user_id is not None:
        return str(args.user_id)
    return "default"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="contextdb")
    parser.add_argument("--storage-url", default=None, help="Override storage URL.")
    parser.add_argument("--user-id", default=None, help="Optional user_id scope.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_add = sub.add_parser("add", help="Add a memory.")
    p_add.add_argument("content")
    p_add.add_argument(
        "--type",
        choices=[t.value for t in MemoryType],
        default=MemoryType.FACTUAL.value,
    )
    p_add.add_argument("--source", default="")

    p_search = sub.add_parser("search", help="Search memories.")
    p_search.add_argument("query")
    p_search.add_argument("--top-k", type=int, default=5)

    sub.add_parser("stats", help="Print store statistics.")

    p_export = sub.add_parser(
        "export",
        help="Export local memories as cmf/v1 JSONL or portable MEMORY.md Markdown.",
    )
    p_export.add_argument(
        "path",
        nargs="?",
        default=None,
        help="Optional output file path (equivalent to -o/--output; defaults to stdout).",
    )
    p_export.add_argument(
        "-o",
        "--output",
        dest="output",
        default=None,
        help="Write export output to this file instead of stdout.",
    )
    p_export.add_argument(
        "--db",
        default=None,
        help="Path to a local SQLite database file (or storage URL).",
    )
    p_export.add_argument(
        "--format",
        dest="export_format",
        choices=list(SUPPORTED_EXPORT_FORMATS),
        default="cmf_v1",
        help="Export format (default: cmf_v1).",
    )
    p_export.add_argument(
        "--user-id",
        dest="sub_user_id",
        default=None,
        help="User scope to export (default: default).",
    )
    p_export.add_argument(
        "--include-archived",
        action="store_true",
        default=False,
        help="Include archived and superseded memories.",
    )
    p_export.add_argument(
        "--embedding-model",
        default=None,
        help="Optional embedding model override (defaults to local mock offline).",
    )

    p_import = sub.add_parser(
        "import",
        help="Import portable memories (cmf/v1, ChatGPT, Claude, Mem0, or Markdown).",
    )
    p_import.add_argument(
        "path",
        help="Input file path, or '-' to read from stdin.",
    )
    p_import.add_argument(
        "--db",
        default=None,
        help="Path to a local SQLite database file (or storage URL).",
    )
    p_import.add_argument(
        "--from",
        dest="source_format",
        choices=list(SUPPORTED_IMPORT_FORMATS),
        default="auto",
        help="Input format (default: auto).",
    )
    p_import.add_argument(
        "--user-id",
        dest="sub_user_id",
        default=None,
        help="User scope to import into (default: default).",
    )
    p_import.add_argument(
        "--source",
        dest="default_source",
        choices=["user_stated", "agent_inferred", "third_party"],
        default="user_stated",
        help="Default epistemic source for formats without provenance (default: user_stated).",
    )
    p_import.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Parse and validate without writing to the database.",
    )
    p_import.add_argument(
        "--embedding-model",
        default=None,
        help="Optional embedding model override (defaults to local mock offline).",
    )

    p_serve = sub.add_parser("serve", help="Serve HTTP JSON (and /mcp) for non-Python hosts.")
    p_serve.add_argument("--http", action="store_true", default=True, help="HTTP JSON API.")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8080)
    p_serve.add_argument("--token", default=None, help="Bearer token. Or CONTEXTDB_SERVE_TOKEN.")
    p_serve.add_argument(
        "--allow-anonymous",
        action="store_true",
        help="Allow unauthenticated requests (loopback only unless you pass this).",
    )

    return parser


async def _run(args: argparse.Namespace) -> int:
    if args.command == "import":
        user_id = _resolve_portability_user_id(args)
        kwargs = _portability_client_kwargs(args)
        payload = (
            sys.stdin.read()
            if args.path == "-"
            else Path(args.path).read_text(encoding="utf-8")
        )
        client = init(user_id=user_id, **kwargs)
        try:
            report = await import_memories(
                client,
                payload,
                user_id=user_id,
                fmt=args.source_format,
                default_source=args.default_source,
                dry_run=args.dry_run,
            )
            print(
                json.dumps(
                    {
                        "schema_version": report.schema_version,
                        "format_detected": report.format_detected,
                        "user_id": report.user_id,
                        "dry_run": report.dry_run,
                        "imported": report.imported,
                        "skipped": report.skipped,
                        "parsed": len(report.records),
                        "memory_ids": report.memory_ids,
                    },
                    indent=2,
                )
            )
            return 0
        finally:
            await client.close()

    if args.command == "export":
        user_id = _resolve_portability_user_id(args)
        kwargs = _portability_client_kwargs(args)
        output_path = args.output or args.path
        client = init(user_id=user_id, **kwargs)
        try:
            serialized = await export_memories(
                client,
                user_id=user_id,
                fmt=args.export_format,
                include_archived=args.include_archived,
            )
            if output_path:
                out_file = Path(output_path)
                out_file.parent.mkdir(parents=True, exist_ok=True)
                out_file.write_text(serialized, encoding="utf-8")
                exported_count = (
                    sum(1 for line in serialized.splitlines() if line.strip())
                    if args.export_format == "cmf_v1"
                    else sum(
                        1
                        for line in serialized.splitlines()
                        if line.lstrip().startswith("- ")
                    )
                )
                print(
                    json.dumps(
                        {
                            "format": args.export_format,
                            "user_id": user_id,
                            "exported": exported_count,
                            "output": str(out_file),
                        },
                        indent=2,
                    )
                )
            else:
                sys.stdout.write(serialized)
            return 0
        finally:
            await client.close()

    kwargs = {}
    if args.storage_url:
        kwargs["storage_url"] = args.storage_url
    client = init(user_id=args.user_id, **kwargs)
    try:
        if args.command == "add":
            item = await client.add(
                content=args.content,
                memory_type=MemoryType(args.type),
                source=args.source,
            )
            print(json.dumps({"id": item.id, "content": item.content}, indent=2))
        elif args.command == "search":
            hits = await client.search(args.query, top_k=args.top_k)
            print(
                json.dumps(
                    [{"id": m.id, "content": m.content} for m in hits], indent=2
                )
            )
        elif args.command == "stats":
            stats = await client.stats()
            print(json.dumps(stats, indent=2, default=str))
        elif args.command == "serve":
            from contextdb.serve import serve_http

            await serve_http(
                client,
                host=args.host,
                port=args.port,
                token=args.token,
                allow_anonymous=args.allow_anonymous,
            )
            return 0
        else:
            return 1
        return 0
    finally:
        await client.close()


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    return asyncio.run(_run(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
