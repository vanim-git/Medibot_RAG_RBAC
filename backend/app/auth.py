"""Demo user store and signed, role-tagged session tokens.

Tokens are signed with itsdangerous (HMAC) so the role cannot be tampered with on the
client. The server always derives the role from the token, never from free text.
"""
from __future__ import annotations

import hmac

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

from .config import SECRET_KEY, TOKEN_MAX_AGE_SECONDS

# Demo accounts from the assignment brief (username -> password, role, display name).
DEMO_USERS: dict[str, dict[str, str]] = {
    "dr.mehta": {"password": "doctor", "role": "doctor", "name": "Dr. Mehta"},
    "nurse.priya": {"password": "nurse", "role": "nurse", "name": "Nurse Priya"},
    "billing.ravi": {"password": "billing_executive", "role": "billing_executive", "name": "Ravi (Billing)"},
    "tech.anand": {"password": "technician", "role": "technician", "name": "Anand (Biomedical)"},
    "admin.sys": {"password": "admin", "role": "admin", "name": "System Admin"},
}

_serializer = URLSafeTimedSerializer(SECRET_KEY, salt="medibot-session")
_bearer = HTTPBearer(auto_error=False)


def authenticate(username: str, password: str) -> dict[str, str] | None:
    user = DEMO_USERS.get(username.strip().lower())
    if user and hmac.compare_digest(user["password"], password):
        return {"username": username.strip().lower(), "role": user["role"], "name": user["name"]}
    return None


def issue_token(user: dict[str, str]) -> str:
    return _serializer.dumps({"sub": user["username"], "role": user["role"]})


def decode_token(token: str) -> dict[str, str]:
    try:
        return _serializer.loads(token, max_age=TOKEN_MAX_AGE_SECONDS)
    except SignatureExpired:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Session expired, please log in again")
    except BadSignature:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid session token")


def current_user(creds: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> dict[str, str]:
    if creds is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing bearer token")
    return decode_token(creds.credentials)
