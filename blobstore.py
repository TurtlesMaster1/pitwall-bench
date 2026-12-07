"""Minimal Vercel Blob client (stdlib): put/get/list with the store's read-write token.

Token: env BLOB_READ_WRITE_TOKEN. Public store: reads go straight to the public URL.
"""
import json, os, urllib.parse, urllib.request

API = "https://vercel.com/api/blob"
VERSION = "11"


def _token():
    t = os.environ.get("BLOB_READ_WRITE_TOKEN", "")
    if not t:
        raise RuntimeError("BLOB_READ_WRITE_TOKEN not set")
    return t


def put(pathname, data, content_type="application/json", max_age=60):
    if isinstance(data, str):
        data = data.encode()
    req = urllib.request.Request(API + "/?pathname=" + urllib.parse.quote(pathname), data=data, method="PUT", headers={
        "authorization": "Bearer " + _token(), "x-api-version": VERSION, "x-content-type": content_type,
        "x-add-random-suffix": "0", "x-allow-overwrite": "1", "x-cache-control-max-age": str(max_age),
        "x-vercel-blob-access": "public"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def put_json(pathname, obj, max_age=60):
    return put(pathname, json.dumps(obj, separators=(",", ":")), max_age=max_age)


def list_blobs(prefix="", limit=1000):
    out, cursor = [], None
    while True:
        q = {"prefix": prefix, "limit": str(limit)}
        if cursor:
            q["cursor"] = cursor
        req = urllib.request.Request(API + "?" + urllib.parse.urlencode(q), headers={
            "authorization": "Bearer " + _token(), "x-api-version": VERSION})
        with urllib.request.urlopen(req, timeout=60) as r:
            d = json.loads(r.read())
        out += d.get("blobs", [])
        cursor = d.get("cursor")
        if not d.get("hasMore"):
            return out


def base_url():
    """Public base URL of the store (from the token's store id)."""
    sid = _token().split("_")[3].lower()
    return "https://%s.public.blob.vercel-storage.com" % sid


def get_json(pathname, default=None):
    url = base_url() + "/" + pathname + "?t=" + os.urandom(4).hex()   # bypass CDN cache
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return default
        raise
