#!/usr/bin/env python3
"""Tests fetch_asset against a loopback server, so none needs the internet. ctest registers this as build.fetch_asset."""

from __future__ import annotations

import contextlib
import hashlib
import io
import socketserver
import sys
import tarfile
import tempfile
import threading
import unittest
import zipfile
from http.server import BaseHTTPRequestHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fetch_asset import Asset, FetchError, fetch

PAYLOAD = bytes(range(256)) * 4096
OTHER = bytes(reversed(range(256))) * 65536


def _archive() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
        archive.writestr("set/other.bin", OTHER)
        archive.writestr("set/wanted.bin", PAYLOAD, zipfile.ZIP_DEFLATED)
    return buffer.getvalue()


def _tarball() -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, content in (("set/other.bin", OTHER), ("set/wanted.bin", PAYLOAD)):
            entry = tarfile.TarInfo(name)
            entry.size = len(content)
            archive.addfile(entry, io.BytesIO(content))
    return buffer.getvalue()


TARBALL = _tarball()
FILES = {
    "/plain.bin": PAYLOAD,
    "/set.zip": _archive(),
    "/rangeless.zip": _archive(),
    "/set.tar.gz": TARBALL,
    "/short.tar.gz": TARBALL[: len(TARBALL) // 2],
}


class Handler(BaseHTTPRequestHandler):
    requests = 0

    def do_HEAD(self) -> None:
        self._respond(body=False)

    def do_GET(self) -> None:
        self._respond(body=True)

    def _respond(self, body: bool) -> None:
        type(self).requests += 1
        data = FILES.get(self.path)
        if data is None:
            self.send_error(404)
            return
        requested = self.headers.get("Range", "")
        ranged = requested != "" and self.path != "/rangeless.zip"
        if ranged:
            data = data[int(requested.removeprefix("bytes=").removesuffix("-")):]
        self.send_response(206 if ranged else 200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if body:
            # The client closes a range once it has the member.
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(data)

    def log_message(self, *_: object) -> None:
        pass


class Server(socketserver.ThreadingTCPServer):
    """Not http.server's own, whose bind waits seconds on a reverse DNS lookup."""

    daemon_threads = True


class FetchTest(unittest.TestCase):
    def setUp(self) -> None:
        self.server = Server(("127.0.0.1", 0), Handler)
        self.addCleanup(self.server.server_close)
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        self.addCleanup(self.server.shutdown)
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.out = Path(scratch.name) / "nested" / "asset.bin"

    def asset(self, path: str, member: str | None = None, content: bytes = PAYLOAD) -> Asset:
        return Asset(f"http://127.0.0.1:{self.server.server_address[1]}{path}", hashlib.sha256(content).hexdigest(), member)

    def assert_refused(self, asset: Asset, reason: str) -> None:
        with self.assertRaisesRegex(FetchError, reason):
            fetch(asset, self.out)
        self.assertEqual(list(self.out.parent.iterdir()), [], "a refused download left a file behind")

    def test_whole_file(self) -> None:
        fetch(self.asset("/plain.bin"), self.out)
        self.assertEqual(self.out.read_bytes(), PAYLOAD)

    def test_zip_member(self) -> None:
        fetch(self.asset("/set.zip", "set/wanted.bin"), self.out)
        self.assertEqual(self.out.read_bytes(), PAYLOAD)

    def test_tar_member(self) -> None:
        fetch(self.asset("/set.tar.gz", "set/wanted.bin"), self.out)
        self.assertEqual(self.out.read_bytes(), PAYLOAD)

    def test_missing_tar_member_is_refused(self) -> None:
        self.assert_refused(self.asset("/set.tar.gz", "set/absent.bin"), "absent")

    def test_truncated_tar_is_refused(self) -> None:
        self.assert_refused(self.asset("/short.tar.gz", "set/wanted.bin"), "short")

    def test_verified_file_is_not_fetched_again(self) -> None:
        fetch(self.asset("/plain.bin"), self.out)
        before = Handler.requests
        fetch(self.asset("/plain.bin"), self.out)
        self.assertEqual(Handler.requests, before)

    def test_stale_file_is_replaced(self) -> None:
        self.out.parent.mkdir()
        self.out.write_bytes(b"an earlier version")
        fetch(self.asset("/plain.bin"), self.out)
        self.assertEqual(self.out.read_bytes(), PAYLOAD)

    def test_wrong_content_is_refused(self) -> None:
        self.assert_refused(self.asset("/plain.bin", content=OTHER), "expected")

    def test_missing_file_is_refused(self) -> None:
        self.assert_refused(self.asset("/absent.bin"), "404")

    def test_missing_member_is_refused(self) -> None:
        self.assert_refused(self.asset("/set.zip", "set/absent.bin"), "absent")

    def test_server_without_ranges_is_refused(self) -> None:
        self.assert_refused(self.asset("/rangeless.zip", "set/wanted.bin"), "byte-range")


if __name__ == "__main__":
    unittest.main()
