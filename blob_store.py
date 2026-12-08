"""Vercel Blob for videos that are too large to send through the app itself."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
import urllib.error
import urllib.request
from urllib.parse import quote

API = "https://vercel.com/api/blob"
MAX_BYTES = 500 * 1024 * 1024


class BlobStoreError(Exception):
    """The file store did not accept the upload."""


def _token() -> str:
    token = os.environ.get("BLOB_READ_WRITE_TOKEN") or ""
    if token.count("_") < 4:
        raise BlobStoreError("File storage is not configured on the live site yet.")
    return token


def _store_id(token: str | None = None) -> str:
    return (token or _token()).split("_")[3]


def client_token(pathname: str, content_type: str) -> dict:
    """A short-lived token the browser uses to upload straight to storage."""
    token = _token()
    payload_obj = {
        "pathname": pathname,
        "maximumSizeInBytes": MAX_BYTES,
        "addRandomSuffix": True,
        "allowedContentTypes": ["video/*", "audio/*", "application/octet-stream"],
        "ttlDays": 1,
        "validUntil": int(time.time() * 1000) + 60 * 60 * 1000,
    }
    if content_type:
        payload_obj["allowedContentTypes"] = ["video/*", "audio/*", "application/octet-stream", content_type]
    payload = base64.b64encode(json.dumps(payload_obj, separators=(",", ":")).encode()).decode()
    signature = hmac.new(token.encode(), payload.encode(), hashlib.sha256).hexdigest()
    wrapped = base64.b64encode(f"{signature}.{payload}".encode()).decode()
    return {
        "clientToken": f"vercel_blob_client_{_store_id(token)}_{wrapped}",
        "storeId": _store_id(token),
    }


def _request(url: str, data: bytes | None, headers: dict, method: str) -> dict:
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            body = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise BlobStoreError(detail or "The file store rejected the upload.") from exc
    if not body:
        return {}
    return json.loads(body.decode())


def _server_headers(content_type: str, extra: dict | None = None) -> dict:
    token = _token()
    headers = {
        "authorization": f"Bearer {token}",
        "x-api-version": "13",
        "x-vercel-blob-store-id": _store_id(token),
        "x-vercel-blob-access": "public",
        "x-content-type": content_type,
        "x-allow-overwrite": "1",
        "x-add-random-suffix": "0",
        "x-ttl-days": "1",
    }
    if extra:
        headers.update(extra)
    return headers


def put_bytes(pathname: str, data: bytes, content_type: str) -> str:
    headers = _server_headers(content_type, {"x-content-length": str(len(data))})
    result = _request(f"{API}/?pathname={quote(pathname)}", data, headers, "PUT")
    url = result.get("url") or ""
    if not url:
        raise BlobStoreError("The file store did not return a link.")
    return url


def upload_chunks(pathname: str, chunks, content_type: str, verify=None) -> str:
    """Send a video in pieces so a large burned file never has to sit on disk."""
    created = _request(
        f"{API}/mpu?pathname={quote(pathname)}",
        b"",
        _server_headers(content_type, {"x-mpu-action": "create", "content-length": "0"}),
        "POST",
    )
    upload_id = created.get("uploadId") or ""
    key = created.get("key") or ""
    if not upload_id or not key:
        raise BlobStoreError("The file store did not start the upload.")
    parts = []
    for number, chunk in enumerate(chunks, start=1):
        if not chunk:
            continue
        part = _request(
            f"{API}/mpu?pathname={quote(pathname)}",
            chunk,
            _server_headers(
                content_type,
                {
                    "x-mpu-action": "upload",
                    "x-mpu-key": quote(key, safe=""),
                    "x-mpu-upload-id": upload_id,
                    "x-mpu-part-number": str(number),
                    "x-content-length": str(len(chunk)),
                },
            ),
            "POST",
        )
        etag = part.get("etag") or part.get("ETag") or ""
        if not etag:
            raise BlobStoreError("A piece of the video did not upload.")
        parts.append({"etag": etag, "partNumber": number})
    if not parts:
        raise BlobStoreError("The subtitled video was empty.")
    if verify:
        verify()
    result = _request(
        f"{API}/mpu?pathname={quote(pathname)}",
        json.dumps(parts).encode(),
        _server_headers(
            content_type,
            {
                "x-mpu-action": "complete",
                "x-mpu-key": quote(key, safe=""),
                "x-mpu-upload-id": upload_id,
                "content-type": "application/json",
            },
        ),
        "POST",
    )
    url = result.get("url") or ""
    if not url:
        raise BlobStoreError("The file store did not finish the upload.")
    return url


def public_url(pathname: str) -> str:
    safe = "/".join(quote(part, safe="") for part in pathname.split("/"))
    return f"https://{_store_id()}.public.blob.vercel-storage.com/{safe}"


def get_json(pathname: str) -> dict | None:
    request = urllib.request.Request(public_url(pathname))
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        return None
    except (OSError, json.JSONDecodeError):
        return None


def get_bytes(url: str, dest) -> None:
    request = urllib.request.Request(url)
    with urllib.request.urlopen(request, timeout=180) as response, dest.open("wb") as handle:
        while True:
            block = response.read(1024 * 1024)
            if not block:
                break
            handle.write(block)
