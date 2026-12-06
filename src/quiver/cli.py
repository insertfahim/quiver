"""Command-line interface.

quiver serve --data-dir ./data
quiver create docs --dim 384 --metric cosine
quiver upsert docs points.jsonl
quiver search docs --vector '[0.1, 0.2, ...]' -k 5 --filter '{"lang": "en"}'
quiver search docs --vector '[...]' --text 'hnsw graphs'        # hybrid
"""

import argparse
import json
import sys
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager as ContextManager
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

from quiver.models import Point

if TYPE_CHECKING:
    from quiver.client import QuiverClient

DEFAULT_URL = "http://127.0.0.1:8000"


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return int(args.handler(args))
    except Exception as exc:  # report every failure the same way at the CLI boundary
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="quiver", description="quiver vector database")
    parser.add_argument("--url", default=DEFAULT_URL, help="server URL for client commands")
    sub = parser.add_subparsers(required=True)

    serve = sub.add_parser("serve", help="run the HTTP server")
    serve.add_argument("--data-dir", type=Path, default=Path("data"))
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--sync", choices=["always", "none"], default="always")
    serve.add_argument("--log-level", default="info")
    serve.set_defaults(handler=_serve)

    sub.add_parser("list", help="list collections").set_defaults(handler=_list)

    create = sub.add_parser("create", help="create a collection")
    create.add_argument("name")
    create.add_argument("--dim", type=int, required=True)
    create.add_argument("--metric", choices=["cosine", "l2", "ip"], default="cosine")
    create.add_argument("--m", type=int, default=16)
    create.add_argument("--ef-construction", type=int, default=200)
    create.add_argument("--ef-search", type=int, default=64)
    create.add_argument("--quantization", choices=["none", "int8"], default="none")
    create.set_defaults(handler=_create)

    info = sub.add_parser("info", help="show collection stats")
    info.add_argument("name")
    info.set_defaults(handler=_info)

    drop = sub.add_parser("drop", help="drop a collection")
    drop.add_argument("name")
    drop.set_defaults(handler=_drop)

    upsert = sub.add_parser("upsert", help="upsert points from a JSONL file ('-' for stdin)")
    upsert.add_argument("name")
    upsert.add_argument("file")
    upsert.add_argument("--batch-size", type=int, default=500)
    upsert.set_defaults(handler=_upsert)

    search = sub.add_parser("search", help="vector search, or hybrid with --text")
    search.add_argument("name")
    search.add_argument("--vector", type=json.loads, required=True, help="JSON array")
    search.add_argument("--text", help="also run BM25 and fuse with RRF")
    search.add_argument("-k", type=int, default=10)
    search.add_argument("--filter", type=json.loads, default=None, help="JSON filter")
    search.set_defaults(handler=_search)
    return parser


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    from quiver.database import Database
    from quiver.server import create_app
    from quiver.server.observability import configure_logging

    configure_logging(args.log_level)
    db = Database(args.data_dir, sync=args.sync)
    try:
        uvicorn.run(create_app(db), host=args.host, port=args.port, log_config=None)
    finally:
        db.close()
    return 0


def _client(args: argparse.Namespace) -> "QuiverClient":
    from quiver.client import QuiverClient  # imported lazily: httpx is an optional extra

    return QuiverClient(args.url)


def _print(data: Any) -> None:
    print(json.dumps(data, indent=2, default=str))


def _list(args: argparse.Namespace) -> int:
    with _client(args) as qc:
        _print(qc.list_collections())
    return 0


def _create(args: argparse.Namespace) -> int:
    with _client(args) as qc:
        info = qc.create_collection(
            args.name,
            args.dim,
            metric=args.metric,
            m=args.m,
            ef_construction=args.ef_construction,
            ef_search=args.ef_search,
            quantization=args.quantization,
        )
        _print(asdict(info))
    return 0


def _info(args: argparse.Namespace) -> int:
    with _client(args) as qc:
        _print(asdict(qc.get_collection(args.name)))
    return 0


def _drop(args: argparse.Namespace) -> int:
    with _client(args) as qc:
        qc.drop_collection(args.name)
    return 0


def read_points(lines: Iterator[str]) -> Iterator[Point]:
    """Parse JSONL lines of ``{"id", "vector", "payload"?, "text"?}``."""
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            yield Point(row["id"], row["vector"], row.get("payload", {}), row.get("text"))
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"line {number}: expected {{id, vector, ...}}: {exc}") from exc


def _open_input(path: str) -> ContextManager[TextIO]:
    return nullcontext(sys.stdin) if path == "-" else Path(path).open(encoding="utf-8")


def _upsert(args: argparse.Namespace) -> int:
    total = 0
    with _open_input(args.file) as stream, _client(args) as qc:
        batch: list[Point] = []
        for point in read_points(iter(stream)):
            batch.append(point)
            if len(batch) >= args.batch_size:
                total += qc.upsert(args.name, batch)
                batch = []
        if batch:
            total += qc.upsert(args.name, batch)
    _print({"upserted": total})
    return 0


def _search(args: argparse.Namespace) -> int:
    with _client(args) as qc:
        if args.text:
            result = qc.hybrid_search(args.name, args.vector, args.text, args.k, filter=args.filter)
        else:
            result = qc.search(args.name, args.vector, args.k, filter=args.filter)
        _print({"took_ms": result.took_ms, "hits": [asdict(h) for h in result.hits]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
