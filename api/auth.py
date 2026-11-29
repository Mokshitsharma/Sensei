"""Clerk session-JWT verification for the paper-trading routes — the only
part of the API that needs a real user identity. Nothing else in the
backend requires auth (see api/main.py's CORS/rate-limit setup, which is
otherwise fully public/GET).

Verifies the RS256 JWT Clerk issues (sent by the frontend as
`Authorization: Bearer <token>`, from `useAuth().getToken()` /
`auth().getToken()`) against Clerk's own JWKS — no shared secret needed.
"""

import base64
import os

import jwt
from fastapi import Header, HTTPException
from jwt import PyJWKClient
from jwt.exceptions import PyJWKClientConnectionError

from api.cache import ttl_cache
from src.security.outbound import BREAKERS


def _default_jwks_url() -> str:
    # Fallback derived from the dev Clerk publishable key already checked
    # into frontend/.env.local — publishable keys are not secret. Set
    # CLERK_JWKS_URL explicitly once you claim your own Clerk app
    # (see PLAN_2026-08-16.md) to override this.
    pk = os.environ.get("CLERK_PUBLISHABLE_KEY", "pk_test_ZW5hYmxpbmctZmlyZWZseS0xNi5jbGVyay5hY2NvdW50cy5kZXYk")
    encoded = pk.split("_", 2)[-1]
    domain = base64.b64decode(encoded + "=" * (-len(encoded) % 4)).decode().rstrip("$")
    return f"https://{domain}/.well-known/jwks.json"


_JWKS_URL = os.environ.get("CLERK_JWKS_URL", _default_jwks_url())


@ttl_cache(3600)
def _jwks_client() -> PyJWKClient:
    # lifespan=3600: the fetched key set is reused for an hour, so a Clerk
    # outage shorter than that does not affect logged-in users (cached fallback).
    return PyJWKClient(_JWKS_URL, timeout=5, lifespan=3600)


ANONYMOUS = "anonymous"


def auth_enabled() -> bool:
    """Sign-in is OFF unless SENSEI_AUTH=clerk (owner's choice, 2026-11-29). Off: every caller is the same
    anonymous user, predictions are open to all and paper-trade writes are refused (api/routes/*)."""
    return os.environ.get("SENSEI_AUTH", "off").strip().lower() == "clerk"


def get_current_user_id(authorization: str | None = Header(default=None)) -> str:
    if not auth_enabled():
        return ANONYMOUS
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token")
    token = authorization.removeprefix("Bearer ").strip()
    if not token or len(token) > 4096:
        raise HTTPException(status_code=401, detail="Invalid or expired token")

    breaker = BREAKERS["clerk_jwks"]
    if not breaker.allow():
        raise HTTPException(status_code=503, detail="Sign-in service unavailable, retry shortly",
                            headers={"Retry-After": "60"})
    try:
        signing_key = _jwks_client().get_signing_key_from_jwt(token)
        breaker.record(True)
    except PyJWKClientConnectionError:
        breaker.record(False)  # only network failures count towards opening the circuit
        raise HTTPException(status_code=503, detail="Sign-in service unavailable, retry shortly",
                            headers={"Retry-After": "30"})
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid or expired token")

    try:
        payload = jwt.decode(
            token,
            signing_key.key,
            algorithms=["RS256"],
            options={"verify_aud": False, "require": ["exp", "sub"]},
        )
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid or expired token")

    user_id = payload.get("sub")
    if not user_id:
        raise HTTPException(status_code=401, detail="Token missing subject")
    return user_id
