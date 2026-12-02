#!/usr/bin/env python3
"""Exchange a Dofus Touch OAuth authorization code (from dofustouch://authorized?code=...) for tokens.

Writes auth/token.json with expiry. Re-auth without human means: if refresh_token present,
call refresh.py; only a new browser/code flow requires a human.

Host OAuth details (measured from scripts/android-micro-auth.go):
  POST https://auth.ankama.com/token
    grant_type=authorization_code
    client_id=18
    code=<code>
    code_verifier=<pkce verifier>
    redirect_uri=dofustouch://authorized
  Headers: User-Agent Android-like, Origin https://www.dofus-touch.com, Referer https://www.dofus-touch.com/, X-Requested-With com.ankama.dofustouch
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import requests

ROOT = Path(__file__).resolve().parent.parent
AUTH_DIR = ROOT / "auth"
TOKEN_FILE = AUTH_DIR / "token.json"
UA = "Mozilla/5.0 (Linux; Android 10; SM-A515F Build/QP1A.190711.020) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/112.0.5615.137 Mobile Safari/537.36"

ANKAMA_TOKEN_URL = os.environ.get("ANKAMA_TOKEN_URL", "https://auth.ankama.com/token")
DOFUS_ORIGIN_URL = os.environ.get("DOFUS_ORIGIN_URL", "https://www.dofus-touch.com")
DOFUS_REDIRECT_URI = os.environ.get("DOFUS_REDIRECT_URI", "dofustouch://authorized")


def parse_code(arg: str) -> str:
    if arg.startswith("dofus") or arg.startswith("http") or "?" in arg:
        u = urlparse(arg)
        qs = parse_qs(u.query)
        code = (qs.get("code") or [None])[0]
        if not code:
            raise SystemExit(f"no 'code' param in: {arg}")
        return code
    return arg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True, help="authorization code or full deeplink URL")
    ap.add_argument("--verifier", required=True, help="PKCE code_verifier used to start login")
    ap.add_argument("--redirect-uri", default=DOFUS_REDIRECT_URI)
    args = ap.parse_args()

    code = parse_code(args.code)
    form = {
        "grant_type": "authorization_code",
        "client_id": "18",
        "code": code,
        "code_verifier": args.verifier,
        "redirect_uri": args.redirect_uri,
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
        raise SystemExit(f"exchange failed HTTP {resp.status_code}: {resp.text[:500]}")
    data = resp.json()
    expires_in = data.get("expires_in")
    now = time.time()
    out = {
        "token_type": data.get("token_type"),
        "access_token": data.get("access_token"),
        "refresh_token": data.get("refresh_token"),
        "expires_in": expires_in,
        "expires_at_epoch": (now + float(expires_in)) if expires_in is not None else None,
        "account_id": data.get("account_id"),
        "account_login": data.get("account_login"),
        "nickname": data.get("nickname"),
        "saved_at_epoch": now,
        "redirect_uri": args.redirect_uri,
        "client_id": "18",
    }
    AUTH_DIR.mkdir(parents=True, exist_ok=True)
    tmp = TOKEN_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    tmp.replace(TOKEN_FILE)
    print(f"wrote {TOKEN_FILE} (expires_at_epoch={out['expires_at_epoch']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
