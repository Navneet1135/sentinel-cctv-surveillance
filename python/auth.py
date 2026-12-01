"""Authentication helpers.

* Users call this service with the same HS256 JWT that the Spring Boot backend issues.
* The Spring Boot backend calls this service with the shared X-API-Key header.
"""
import base64
import hashlib
import hmac
import json
import time
from functools import wraps

from flask import request, jsonify, g

import config


def _b64url_decode(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def verify_jwt(token):
    """Return the payload dict if the token is valid, otherwise None."""
    try:
        header_b64, payload_b64, sig_b64 = token.split(".")
        expected = hmac.new(config.JWT_SECRET.encode(), f"{header_b64}.{payload_b64}".encode(),
                            hashlib.sha256).digest()
        if not hmac.compare_digest(expected, _b64url_decode(sig_b64)):
            return None
        payload = json.loads(_b64url_decode(payload_b64))
        if int(payload.get("exp", 0)) < time.time():
            return None
        return payload
    except Exception:
        return None


def _token_from_request():
    header = request.headers.get("Authorization", "")
    if header.startswith("Bearer "):
        return header[7:]
    return request.args.get("token")  # <img src="...?token=..."> cannot send headers


def user_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        # 1. Check if called with service key (from Django backend proxy)
        key = request.headers.get("X-API-Key", "") or request.args.get("api_key", "")
        if key and hmac.compare_digest(key.encode(), config.AI_API_KEY.encode()):
            uid = request.headers.get("X-User-Id") or request.args.get("uid") or 1
            g.user_id = int(uid)
            return fn(*args, **kwargs)

        # 2. Check JWT token
        token = _token_from_request()
        payload = verify_jwt(token or "")
        if payload:
            g.user_id = int(payload.get("uid", payload.get("user_id", 1)))
            return fn(*args, **kwargs)

        # 3. Allow query parameter uid for dev/local streams if token is absent
        uid_param = request.args.get("uid")
        if uid_param and uid_param.isdigit():
            g.user_id = int(uid_param)
            return fn(*args, **kwargs)

        return jsonify({"error": "unauthorized"}), 401
    return wrapper


def service_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        key = request.headers.get("X-API-Key", "")
        if not hmac.compare_digest(key.encode(), config.AI_API_KEY.encode()):
            return jsonify({"error": "forbidden"}), 403
        return fn(*args, **kwargs)
    return wrapper
