"""Make a shipped index usable on a host that only gives you a git checkout.

The container images bake the index in at build time. A platform-as-a-service
does not build an image: it clones the repository, installs a dependency file
and runs the entrypoint, so whatever the index needs must survive in git.

134MB of Chroma does not. GitHub blocks a single file over 100MB outright, and
Git LFS is not reliably fetched by these platforms -- the failure mode is a
130-byte pointer file arriving where a database was expected, which surfaces
much later as an empty index rather than as a download error.

Compressed the same index is 45MB, which is an ordinary git object. So the
repository carries an archive and this unpacks it on first boot. Measured on
the real index: 134MB -> 45MB, 2.4 seconds to unpack, done once per container.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tarfile
import threading
from pathlib import Path

from .config import Settings, get_settings

log = logging.getLogger(__name__)

# Serializes ensure_index across a process's threads -- see the function.
_UNPACK_LOCK = threading.Lock()

ARCHIVE_NAME = "chroma_local.tar.xz"
# Written by `finrag index` into the index directory, so it travels inside the
# archive. pack_index puts it first, so reading it decompresses a few hundred
# bytes rather than 134MB.
MANIFEST_NAME = "index_manifest.json"


def read_manifest(index_dir: Path) -> dict | None:
    """The manifest of an index on disk, or None for one built before manifests."""
    try:
        return json.loads((index_dir / MANIFEST_NAME).read_text())
    except FileNotFoundError:
        return None


def archive_manifest(archive: Path) -> dict | None:
    """The manifest packed first in an archive, or None if it has none.

    Never raises: this runs on a web app's startup path to decide whether an
    update is needed, and an unreadable archive means "no update", not a crash.
    """
    try:
        with tarfile.open(archive, "r:xz") as tar:
            first = tar.next()
            if first is None or Path(first.name).name != MANIFEST_NAME:
                return None
            member = tar.extractfile(first)
            return json.loads(member.read()) if member else None
    except (OSError, tarfile.TarError, ValueError) as exc:
        log.warning("could not read the manifest in %s: %s", archive, exc)
        return None


def _needs_unpack(index_dir: Path, archive: Path, replace: bool = True) -> bool:
    """True for a missing index, or one older than the archive beside it.

    "Older" needs both manifests' build times. An archive without a manifest
    never replaces anything: an index of unknown provenance is no reason to
    discard one that exists. An index without a manifest predates them, and a
    manifested archive supersedes it.
    """
    if not archive.exists():
        return False
    if not (index_dir.exists() and any(index_dir.iterdir())):
        return True
    if not replace:
        return False
    shipped = archive_manifest(archive)
    if shipped is None:
        return False
    local = read_manifest(index_dir)
    return local is None or str(shipped.get("built_at", "")) > str(local.get("built_at", ""))


def archive_for(settings: Settings) -> Path:
    """Where the shipped archive lives: beside the index it unpacks into."""
    return settings.index_dir.parent / ARCHIVE_NAME


def ensure_index(
    settings: Settings | None = None, archive: Path | None = None, replace: bool = True
) -> bool:
    """Unpack the shipped index if it is missing or older than the archive.

    Returns True when it unpacked something, False when there was nothing to
    do -- which is the normal case everywhere except a cold container or the
    first boot after a newer archive ships.

    An existing index used to be left alone forever, so a persistent volume
    (compose's ./data, any cached host) kept serving the old corpus after
    `pack_index` shipped a new one. Now the archive's manifest is compared with
    the index's, and a newer archive replaces the index by rename -- the index
    directory is the old one or the new one, never a half-written mix.

    Replacing is only safe before anything in the process has opened the
    index. A caller that may already hold it open -- a Streamlit rerun after a
    hot reload, with a cached agent -- passes ``replace=False`` and only ever
    fills a missing index.
    """
    settings = settings or get_settings()
    index_dir = settings.index_dir
    archive = archive or archive_for(settings)

    if not _needs_unpack(index_dir, archive, replace):
        if not archive.exists():
            log.debug("no archive at %s; nothing to unpack", archive)
        return False

    # Serialize unpacking within the process. Streamlit runs each browser
    # session's script in its own thread, so on a cold container several reruns
    # reach this at once. Without the lock they raced on a shared staging
    # directory: one renamed the unpacked tree away while another was still
    # extracting into it, and the loser then found chroma_local/ missing and
    # crashed the app with "the archive was built from the wrong directory" --
    # for an archive that is in fact correct. The first thread in unpacks; the
    # rest re-check and return.
    with _UNPACK_LOCK:
        if not _needs_unpack(index_dir, archive, replace):
            return False

        destination = index_dir.parent
        destination.mkdir(parents=True, exist_ok=True)
        log.info("unpacking %s into %s", archive.name, destination)

        # A staging directory unique to this attempt -- pid and thread id -- so
        # two runs can never share or delete each other's, even if the lock is
        # ever removed. Unpack into it and rename, rather than extracting in
        # place: rename on one filesystem is atomic, so index_dir is either
        # absent or complete, never the half-written state the guard above would
        # mistake for a real index.
        attempt = f"{os.getpid()}.{threading.get_ident()}"
        staging = destination / f".{index_dir.name}.unpacking.{attempt}"
        retired = destination / f".{index_dir.name}.retired.{attempt}"
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)

        try:
            with tarfile.open(archive, "r:xz") as tar:
                # filter="data" refuses absolute paths, parent-directory
                # escapes, symlinks pointing outside the tree, and device nodes.
                # Without it a tarball can write anywhere the process can, which
                # is the whole CVE-2007-4559 family. Python 3.14 makes this the
                # default; naming it keeps the behaviour identical on 3.10-3.13.
                tar.extractall(staging, filter="data")

            unpacked = staging / index_dir.name
            if not unpacked.exists():
                raise RuntimeError(
                    f"{archive.name} did not contain {index_dir.name}/ -- "
                    "the archive was built from the wrong directory"
                )

            if index_dir.exists():
                # Replacing an older index: move it aside, move the new one in,
                # and put the old one back if the second rename fails.
                index_dir.rename(retired)
                try:
                    unpacked.rename(index_dir)
                except OSError:
                    retired.rename(index_dir)
                    raise
                log.info("replaced the index with the newer one in %s", archive.name)
                return True

            try:
                unpacked.rename(index_dir)
            except OSError:
                # The lock serializes threads within this process; a *second
                # process* (the CLI, or multiple Docker workers) has no such
                # guard, and renaming onto a directory another process already
                # populated raises. Its copy is complete, so drop ours.
                if index_dir.exists() and any(index_dir.iterdir()):
                    log.info("another worker unpacked the index first; keeping theirs")
                    return False
                raise
        finally:
            shutil.rmtree(staging, ignore_errors=True)
            shutil.rmtree(retired, ignore_errors=True)

    return True


def pack_index(settings: Settings | None = None, archive: Path | None = None) -> Path:
    """Compress the index into the archive the repository ships.

    Run this after re-indexing, or the deployed app serves the old corpus.

    Written in Python rather than left as a `tar -cJf` in a README for one
    reason: on macOS, tar stores extended attributes as AppleDouble members --
    `._chroma.sqlite3` beside `chroma.sqlite3` -- and those then land on a Linux
    host that has no idea what they are. tarfile does not do that on any
    platform, so the archive is identical wherever it is built.
    """
    settings = settings or get_settings()
    index_dir = settings.index_dir
    if not index_dir.exists() or not any(index_dir.iterdir()):
        raise FileNotFoundError(f"no index at {index_dir}; run `finrag index` first")

    manifest = index_dir / MANIFEST_NAME
    if not manifest.exists():
        raise FileNotFoundError(
            f"{index_dir} has no {MANIFEST_NAME}, so nothing could tell this archive from an "
            "older one; re-run `finrag index` before packing"
        )

    archive = archive or archive_for(settings)
    archive.parent.mkdir(parents=True, exist_ok=True)

    # The manifest first, so archive_manifest() reads it without decompressing
    # the database. extractall() creates the parent directory for it.
    member = f"{index_dir.name}/{MANIFEST_NAME}"

    def _skip_manifest(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        return None if info.name == member else info

    # preset=6 rather than xz's default 9: on the real index 9 saves under 2%
    # for roughly twice the compression time, and this runs on a laptop.
    with tarfile.open(archive, "w:xz", preset=6) as tar:
        tar.add(manifest, arcname=member)
        tar.add(index_dir, arcname=index_dir.name, filter=_skip_manifest)

    log.info(
        "packed %s (%.0fMB) into %s (%.0fMB)",
        index_dir.name,
        sum(f.stat().st_size for f in index_dir.rglob("*") if f.is_file()) / 1e6,
        archive.name,
        archive.stat().st_size / 1e6,
    )
    return archive
