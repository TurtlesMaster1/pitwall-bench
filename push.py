"""Web Push to the 2D site's subscribers. Env: VAPID_PRIVATE, PUSH_SUBS_PATH and BLOB_READ_WRITE_TOKEN (blobstore.py).

The subscriptions are written by the site's /api/push-subscribe function: [{endpoint, keys, topics}]. This repo's logs are public:
never log an endpoint, anyone who has it can address that browser.
"""
import json, os
from concurrent.futures import ThreadPoolExecutor

import blobstore

SITE = "https://rapid-juniper-g5p649w-acme-4399.vercel.app"   # who is sending, for the push services


def send(topic, messages, ttl, log=print):
    """Send the messages (dicts the site's sw.js reads: title, body, tag, url) to every browser subscribed to the topic.
    ttl: seconds a push service keeps a message for a browser that is offline."""
    priv, path = os.environ.get("VAPID_PRIVATE"), os.environ.get("PUSH_SUBS_PATH")
    if not messages or not priv or not path:
        return
    from pywebpush import webpush, WebPushException
    subs = [s for s in blobstore.get_json(path, default=[]) or [] if topic in (s.get("topics") or ["uploads"])]   # no topics: saved before there were any
    dead = set()

    def one(s):
        for m in messages:
            try:
                webpush(subscription_info={"endpoint": s["endpoint"], "keys": s["keys"]}, data=json.dumps(m), vapid_private_key=priv,
                        vapid_claims={"sub": SITE}, ttl=ttl, headers={"Urgency": "high"}, timeout=10)
            except WebPushException as e:
                code = getattr(getattr(e, "response", None), "status_code", None)
                if code in (404, 410):
                    dead.add(s["endpoint"])
                    return
                log("push failed:", code)
            except Exception as e:
                log("push error:", type(e).__name__)

    with ThreadPoolExecutor(16) as ex:
        list(ex.map(one, subs))
    log("pushed", len(messages), topic, "message(s) to", len(subs) - len(dead), "browser(s)")
    if dead:
        blobstore.put_json(path, [s for s in blobstore.get_json(path, default=[]) or [] if s["endpoint"] not in dead], max_age=60)
        log("removed", len(dead), "expired subscription(s)")
