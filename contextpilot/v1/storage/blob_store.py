"""Durable content-addressed data-plane blob stores (implements ``BlobStorePort``).

Separates heavy artifact payloads (multi-KB/MB documents, financial tables, tool
outputs) from hot Redis control-plane metadata (versions & stale invalidation):
  - :class:`LocalFSBlobStore` : atomic ``tmp + fsync + os.replace`` sharded files
  - :class:`S3BlobStore`      : wraps any boto3 / S3-compatible client (COS, MinIO, R2, S3)
  - :class:`InMemoryBlobStore`: lightweight thread-safe backend for tests
"""

from __future__ import annotations

import os
import re
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

_HEX_HASH_RE = re.compile(r"^[0-9a-fA-F]{8,128}$")


def _validate_hash(content_hash: str) -> str:
    if not _HEX_HASH_RE.match(content_hash):
        raise ValueError(f"Invalid content_hash {content_hash!r}; expected hex digest")
    return content_hash.lower()


class LocalFSBlobStore:
    """Content-addressed durable filesystem blob store with atomic crash-safe writes."""

    SCHEME = "fileblob://"

    def __init__(self, root_dir: Path | str) -> None:
        self.root = Path(root_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _path_for_hash(self, h: str) -> Path:
        return self.root / h[:2] / h[2:4] / f"{h}.blob"

    def _path_from_uri(self, blob_uri: str) -> Path:
        if not blob_uri.startswith(self.SCHEME):
            raise ValueError(f"Unsupported LocalFSBlobStore URI: {blob_uri!r}")
        h = _validate_hash(blob_uri[len(self.SCHEME) :])
        target = self._path_for_hash(h).resolve()
        # Path traversal guard
        target.relative_to(self.root)
        return target

    def put_blob(self, content_hash: str, data: bytes) -> str:
        h = _validate_hash(content_hash)
        target = self._path_for_hash(h)
        uri = f"{self.SCHEME}{h}"
        if target.exists():
            return uri  # Content-addressed idempotency: immutable blob already on disk
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.parent / f".{h}.{uuid.uuid4().hex[:8]}.tmp"
        try:
            with open(tmp, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, target)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
        return uri

    def get_blob(self, blob_uri: str) -> Optional[bytes]:
        target = self._path_from_uri(blob_uri)
        if not target.exists():
            return None
        return target.read_bytes()

    def delete_blob(self, blob_uri: str) -> bool:
        target = self._path_from_uri(blob_uri)
        try:
            target.unlink()
            return True
        except FileNotFoundError:
            return False

    def exists(self, blob_uri: str) -> bool:
        return self._path_from_uri(blob_uri).exists()


class S3BlobStore:
    """Content-addressed S3/COS/MinIO blob store wrapping any boto3-compatible client."""

    def __init__(
        self,
        s3_client: Any,
        bucket: str,
        *,
        prefix: str = "cp1/blobs",
    ) -> None:
        if not bucket:
            raise ValueError("bucket must be a non-empty string")
        self.client = s3_client
        self.bucket = bucket
        self.prefix = prefix.strip("/")

    def _key_for_hash(self, h: str) -> str:
        base = f"{h[:2]}/{h[2:4]}/{h}.blob"
        return f"{self.prefix}/{base}" if self.prefix else base

    def _parse_uri(self, blob_uri: str) -> tuple[str, str]:
        if not blob_uri.startswith("s3://"):
            raise ValueError(f"Unsupported S3BlobStore URI: {blob_uri!r}")
        rest = blob_uri[5:]
        bucket, _, key = rest.partition("/")
        if not bucket or not key:
            raise ValueError(f"Malformed S3 URI: {blob_uri!r}")
        return bucket, key

    def put_blob(self, content_hash: str, data: bytes) -> str:
        h = _validate_hash(content_hash)
        key = self._key_for_hash(h)
        uri = f"s3://{self.bucket}/{key}"
        if not self.exists(uri):
            self.client.put_object(Bucket=self.bucket, Key=key, Body=data)
        return uri

    def get_blob(self, blob_uri: str) -> Optional[bytes]:
        bucket, key = self._parse_uri(blob_uri)
        try:
            resp = self.client.get_object(Bucket=bucket, Key=key)
        except Exception:
            return None
        body = resp["Body"]
        return body.read() if hasattr(body, "read") else bytes(body)

    def delete_blob(self, blob_uri: str) -> bool:
        bucket, key = self._parse_uri(blob_uri)
        try:
            self.client.delete_object(Bucket=bucket, Key=key)
            return True
        except Exception:
            return False

    def exists(self, blob_uri: str) -> bool:
        bucket, key = self._parse_uri(blob_uri)
        try:
            self.client.head_object(Bucket=bucket, Key=key)
            return True
        except Exception:
            return False


class InMemoryBlobStore:
    """Thread-safe in-memory content-addressed blob store for unit tests."""

    SCHEME = "memblob://"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._blobs: Dict[str, bytes] = {}

    def put_blob(self, content_hash: str, data: bytes) -> str:
        h = _validate_hash(content_hash)
        uri = f"{self.SCHEME}{h}"
        with self._lock:
            self._blobs.setdefault(uri, bytes(data))
        return uri

    def get_blob(self, blob_uri: str) -> Optional[bytes]:
        with self._lock:
            return self._blobs.get(blob_uri)

    def delete_blob(self, blob_uri: str) -> bool:
        with self._lock:
            return self._blobs.pop(blob_uri, None) is not None

    def exists(self, blob_uri: str) -> bool:
        with self._lock:
            return blob_uri in self._blobs

    def count(self) -> int:
        with self._lock:
            return len(self._blobs)
