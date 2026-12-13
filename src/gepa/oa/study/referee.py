"""An outside referee: a separate process that holds the held-out items and releases them once.

The researcher's machine never holds the held-out items. ``serve_referee`` runs on a machine the
researchers cannot read, keeps the items, and writes each release to its own hash-chained record.
``Referee(url)`` stands in for the held-out ``Split`` in a study: it knows the split's name, size, and
fingerprint, so the spec hash pins the held-out items without holding them, and it fetches them only
when the confirm rung opens the held-out split. The referee releases the items to one spec, once; a second
spec asking for them is refused, whatever the researchers' own ledgers say.

    serve_referee(HELD_OUT, name="held-out", record="referee.jsonl", port=8765)   # on the referee's machine
    splits = Splits(dev=Split("dev", DEV), held_out=Referee("http://referee:8765"))  # in the study

The referee holds data and counts looks. It does not run the evaluator, so it cannot see how the
researchers score the items it releases.
"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast

from gepa.oa.study.entities import Split
from gepa.oa.study.ledger import Ledger
from gepa.oa.study.preflight.core import held_out_content_digest, key_hash, split_keys

__all__ = ["Referee", "RefereeError", "key_hash", "serve_referee"]


class RefereeError(RuntimeError):
    """Raised when the referee cannot be reached, or with ``refused`` set, when it refuses a release."""

    def __init__(self, message: str, *, refused: bool = False) -> None:
        """Keep the message and whether the referee refused, rather than could not be reached."""
        super().__init__(message)
        self.refused = refused


def _meta(split: Split) -> dict[str, Any]:
    """Return what the referee tells anyone about its split: no items, only their counts and hashes."""
    return {
        "name": split.name,
        "size": len(split.items),
        "cluster_key": split.cluster_key,
        "fingerprint": split.fingerprint,
        "digest": held_out_content_digest(split),
        "key_hashes": sorted({key_hash(key) for key in split_keys(split)}),
    }


class _Desk:
    """The referee's held-out split, what it declares about it, and its record of releases."""

    def __init__(self, split: Split, record: str | Path) -> None:
        """Keep the split and open the record."""
        self.split = split
        self.meta = _meta(split)
        self.ledger = Ledger.open(record)
        self.lock = threading.Lock()

    def release(self, token: str) -> tuple[int, dict[str, Any]]:
        """Release the items to the first spec that asks and to it again; refuse and record any other spec."""
        if not token:
            return 400, {"error": "a release needs the spec hash as its token"}
        with self.lock:
            released = [entry["payload"]["token"] for entry in self.ledger.events("release")]
            if released and released[0] != token:
                self.ledger.append("refused", {"token": token})
                return 409, {"error": f"these held-out items were released to spec {released[0][:12]}"}
            if not released:
                self.ledger.append("release", {"token": token, "fingerprint": self.meta["fingerprint"]})
        return 200, {"items": list(self.split.items)}


class _Handler(BaseHTTPRequestHandler):
    """Answer ``GET /meta`` and ``POST /release`` for the desk the server holds."""

    @property
    def desk(self) -> _Desk:
        """Return the desk of the server this request came to."""
        return cast(_Server, self.server).desk

    def _send(self, status: int, body: dict[str, Any]) -> None:
        """Write one JSON answer."""
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        """Return what the referee declares about its split."""
        self._send(*((200, self.desk.meta) if self.path == "/meta" else (404, {"error": "unknown path"})))

    def do_POST(self) -> None:
        """Release the items to the spec named by the token, or refuse."""
        if self.path != "/release":
            self._send(404, {"error": "unknown path"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        self._send(*self.desk.release(str(json.loads(self.rfile.read(length) or b"{}").get("token", ""))))

    def log_message(self, format: str, *args: Any) -> None:
        """Stay quiet: the record holds every release and refusal."""
        del format, args


class _Server(ThreadingHTTPServer):
    """An HTTP server that holds one referee desk."""

    def __init__(self, address: tuple[str, int], desk: _Desk) -> None:
        """Bind the server and keep the desk."""
        super().__init__(address, _Handler)
        self.desk = desk


def serve_referee(
    items: Sequence[Any],
    *,
    name: str = "held-out",
    record: str | Path,
    cluster_key: str | None = None,
    host: str = "127.0.0.1",
    port: int = 0,
) -> ThreadingHTTPServer:
    """Serve held-out items to one spec, once, and record every release; returns the running server.

    ``GET /meta`` returns the split's name, size, fingerprint, and key hashes. ``POST /release`` with
    ``{"token": <spec hash>}`` returns the items the first time and to the same token again, and refuses
    any other token. The server runs in a daemon thread; call ``shutdown()`` to stop it.
    """
    server = _Server((host, port), _Desk(Split(name, tuple(items), cluster_key), record))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _call(url: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
    """Call the referee and return its JSON answer, turning a refusal or a network failure into RefereeError."""
    body = None if data is None else json.dumps(data).encode()
    request = urllib.request.Request(url, body, {"Content-Type": "application/json"} if body else {})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        reason = json.loads(exc.read() or b"{}").get("error", str(exc))
        raise RefereeError(f"the referee at {url} refused: {reason}", refused=True) from exc
    except OSError as exc:
        raise RefereeError(f"the referee at {url} cannot be reached: {exc}") from exc


class Referee:
    """The held-out split, kept by an outside referee; use it in place of a held-out ``Split``."""

    def __init__(self, url: str) -> None:
        """Ask the referee what it holds; the items stay sealed until the confirm rung releases them."""
        self.url = url.rstrip("/")
        meta = _call(f"{self.url}/meta")
        self.name: str = meta["name"]
        self.size: int = int(meta["size"])
        self.cluster_key: str | None = meta["cluster_key"]
        self.fingerprint: str = meta["fingerprint"]
        self.digest: str = meta["digest"]
        self.key_hashes: frozenset[str] = frozenset(meta["key_hashes"])
        self._items: tuple[Any, ...] | None = None

    def __repr__(self) -> str:
        """Name the referee, not its items."""
        return f"Referee({self.url!r}, {self.size} items)"

    def release(self, token: str) -> None:
        """Fetch the items for the spec with this hash, and check them against the fingerprint."""
        items = tuple(_call(f"{self.url}/release", {"token": token})["items"])
        if Split(self.name, items, self.cluster_key).fingerprint != self.fingerprint:
            raise RefereeError("the referee released items that do not match the fingerprint it declared", refused=True)
        self._items = items

    @property
    def items(self) -> tuple[Any, ...]:
        """Return the released items; before the confirm rung opens them, refuse."""
        if self._items is None:
            raise RefereeError("the held-out items are with the referee until the confirm rung opens them")
        return self._items
