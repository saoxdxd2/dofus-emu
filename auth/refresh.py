#!/usr/bin/env python3
"""Refresh Dofus Touch OAuth token when possible.

If auth/token.json has a refresh_token and the server supports grant_type=refresh_token,
this refreshes without human interaction. If refresh is unsupported/fails, exits nonzero
and the caller must obtain a new authorization code.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
TOKEN_FILE = ROOT / "auth" / "token.json"
UA = "Mozilla/5.0 (Linux; Android 10; SM-A515F Build/QP1A.190711.020) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/112.0.5615.137 Mobile Safari/537.36"

ANKAMA_TOKEN_URL = os.environ.get("ANKAMA_TOKEN_URL", "https://auth.ankama.com/token")
DOFUS_ORIGIN_URL = os.environ.get("DOFUS_ORIGIN_URL", "https://www.dofus-touch.com")


def main() -> int:
    if not TOKEN_FILE.exists():
        raise SystemExit(f"missing {TOKEN_FILE}")
    tok = json.loads(TOKEN_FILE.read_text(encoding="utf-8"))
    refresh = tok.get("refresh_token")
    if not refresh:
        raise SystemExit("no refresh_token in auth/token.json")
    form = {
        "grant_type": "refresh_token",
        "client_id": tok.get("client_id", "18"),
        "refresh_token": refresh,
    }
    headers = {
        "Content-Type": "application/x-www-form-urlencoded",
        "User-Agent": UA,
        "Origin": DOFUS_ORIGIN_URL,
        "Referer": DOFUS_ORIGIN_URL + "/",
        "X-Requested-With": "com.ankama.dofustouch",
    }
    resp = requests.post(ANKAMA_TOKEN_URL, data=form, headers=headers, timeout=30)
    if resp.status_code != 200:
        raise SystemExit(f"refresh failed HTTP {resp.status_code}: {resp.text[:500]}")
    data = resp.json()
    now = time.time()
    tok.update({
        "token_type": data.get("token_type", tok.get("token_type")),
        "access_token": data.get("access_token"),
        "refresh_token": data.get("refresh_token", refresh),
        "expires_in": data.get("expires_in"),
        "expires_at_epoch": (now + float(data["expires_in"])) if data.get("expires_in") is not None else tok.get("expires_at_epoch"),
        "refreshed_at_epoch": now,
    })
    tmp = TOKEN_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(tok, indent=2) + "\n", encoding="utf-8")
    tmp.replace(TOKEN_FILE)
    print(f"refreshed {TOKEN_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
