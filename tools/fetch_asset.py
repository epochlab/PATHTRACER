#!/usr/bin/env python3
"""Fetches one pinned third-party asset for the build, whole or as one member of its archive, and verifies its SHA-256."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import shutil
import sys
import tarfile
import urllib.request
import zipfile
import zlib
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

TIMEOUT_SECONDS = 60


@dataclass(frozen=True)
class Asset:
    url: str
    sha256: str
    member: str | None = None  # path inside the .zip or .tar.gz at url; None takes the whole response


# Pinned by content: a publisher's change fails the build here rather than altering a render.
ASSETS = {
    # Cem Yuksel's 2026 Utah Teapot exists only as the official page's generator.
    "utah_generator": Asset(
        url="https://graphics.cs.utah.edu/teapot/teapot_generator.wasm",
        sha256="27b36e0e6da2d37427221e8c648715fdf36cb2db6fb32ee585792ed34569510d",
    ),
    # Walt Disney Animation Studios' cloud, CC BY-SA 3.0: 47 MB of a 3 GB archive.
    "wdas_cloud_quarter": Asset(
        url="https://assets.disneyanimation.com/wdas_cloud.zip",
        sha256="279efd7566f4f8f3d05a1cb4529b7e903d64a6b4e91c2edce5824b9b5c9f722a",
        member="wdas_cloud/wdas_cloud_quarter.vdb",
    ),
    # The Stanford Computer Graphics Laboratory's dragon at its full published resolution: research use, credit required.
    "stanford_dragon": Asset(
        url="https://graphics.stanford.edu/pub/3Dscanrep/dragon/dragon_recon.tar.gz",
        sha256="fea87ff48f2aba22fb53e7b67c3ff3f7b8c2a3b3a0653af62c48bba67c6d5744",
        member="dragon_recon/dragon_vrip.ply",
    ),
}


class FetchError(Exception):
    """The asset could not be retrieved, or is not the one pinned."""


class RemoteFile(io.RawIOBase):
    """A seekable HTTP resource: one range request streams from each seek onward, so a zip member costs its own bytes alone."""

    def __init__(self, url: str) -> None:
        self._url = url
        self._position = 0
        self._response: http.client.HTTPResponse | None = None
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=TIMEOUT_SECONDS) as head:
            self._size = int(head.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        position = {io.SEEK_SET: 0, io.SEEK_CUR: self._position, io.SEEK_END: self._size}[whence] + offset
        if position != self._position:
            self._disconnect()
            self._position = position
        return position

    def readinto(self, buffer: memoryview) -> int:  # type: ignore[override]
        if self._position >= self._size:
            return 0
        if self._response is None:
            request = urllib.request.Request(self._url, headers={"Range": f"bytes={self._position}-"})
            self._response = urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS)
            if self._response.status != http.client.PARTIAL_CONTENT:
                raise FetchError("the server ignored a byte-range request")
        count = self._response.readinto(buffer)
        self._position += count
        return count

    def close(self) -> None:
        self._disconnect()
        super().close()

    def _disconnect(self) -> None:
        if self._response is not None:
            self._response.close()
            self._response = None


def _digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _download(asset: Asset, sink: BinaryIO) -> None:
    if asset.member is None:
        with urllib.request.urlopen(asset.url, timeout=TIMEOUT_SECONDS) as response:
            shutil.copyfileobj(response, sink)
        return
    if asset.url.endswith(".tar.gz"):
        # A gzip stream has no index to seek by, so the archive is read through to the member.
        with (
            urllib.request.urlopen(asset.url, timeout=TIMEOUT_SECONDS) as response,
            tarfile.open(fileobj=response, mode="r|gz") as archive,
        ):
            for entry in archive:
                if entry.name == asset.member and (member := archive.extractfile(entry)) is not None:
                    shutil.copyfileobj(member, sink)
                    return
        raise FetchError(f"the archive holds no file {asset.member}")
    with (
        closing(RemoteFile(asset.url)) as remote,
        zipfile.ZipFile(io.BufferedReader(remote)) as archive,
        archive.open(asset.member) as member,
    ):
        shutil.copyfileobj(member, sink)


def fetch(asset: Asset, out: Path) -> None:
    """Leaves `out` holding the pinned bytes and newly stamped, or raises FetchError with `out` untouched."""
    if out.is_file() and _digest(out) == asset.sha256:
        out.touch()
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".part")
    try:
        with partial.open("wb") as sink:
            _download(asset, sink)
        actual = _digest(partial)
        if actual != asset.sha256:
            raise FetchError(f"SHA-256 is {actual}, expected {asset.sha256}")
        partial.replace(out)
    except (OSError, EOFError, KeyError, http.client.HTTPException, tarfile.TarError, zipfile.BadZipFile, zlib.error, FetchError) as error:
        raise FetchError(f"{asset.url}: {error}") from error
    finally:
        partial.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", choices=sorted(ASSETS))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        fetch(ASSETS[args.asset], args.out)
    except FetchError as error:
        print(f"fetch_asset: {args.asset}: {error}", file=sys.stderr)
        return 1
    print(f"fetch_asset: {args.out} is {args.asset}, verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
