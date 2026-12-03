"""Verify identity-provider access tokens and resolve server-owned application grants."""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from typing import Annotated, Literal
from urllib.parse import urlsplit

import jwt
from fastapi import Depends, HTTPException, Request, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from ..config.settings import Settings
from ..config.sql_policy import SqlAccessPolicy

Role = Literal["chat_reader", "department_analyst", "data_admin"]
_ROLES = {"chat_reader", "department_analyst", "data_admin"}
_GROUP = re.compile(r"group:[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}\Z")
_bearer = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class SubjectGrant:
    role: Role
    department_ids: tuple[int, ...]
    groups: tuple[str, ...]


@dataclass(frozen=True)
class VerifiedIdentity:
    subject: str
    scope: str
    grant: SubjectGrant
    document_principals: tuple[str, ...]
    expires_at: int

    @property
    def can_query_sql(self) -> bool:
        return self.grant.role in ("department_analyst", "data_admin")

    def is_active(self) -> bool:
        return time.time() < self.expires_at


def unauthorized() -> HTTPException:
    return HTTPException(401, "A valid access token is required.", headers={"WWW-Authenticate": "Bearer"})


def _load_grants(raw: str) -> dict[str, SubjectGrant]:
    data = json.loads(raw or "{}")
    if not isinstance(data, dict):
        raise ValueError("AUTH_SUBJECT_GRANTS must be a JSON object keyed by the verified subject.")
    grants = {}
    for subject, entry in data.items():
        if (not subject or len(subject) > 255 or not isinstance(entry, dict)
                or not set(entry) <= {"role", "department_ids", "groups"}):
            raise ValueError("Invalid AUTH_SUBJECT_GRANTS entry.")
        role, departments, groups = entry.get("role"), entry.get("department_ids", []), entry.get("groups", [])
        if (not isinstance(role, str) or role not in _ROLES or not isinstance(departments, list)
                or len(departments) > 500 or any(type(value) is not int or not 0 < value < 2**63 for value in departments)
                or not isinstance(groups, list) or len(groups) > 100
                or any(not isinstance(group, str) or not _GROUP.fullmatch(group) for group in groups)):
            raise ValueError("Invalid role, department grant or document group.")
        if role == "department_analyst" and not departments or role != "department_analyst" and departments:
            raise ValueError("Only department analysts require assigned department IDs.")
        grants[subject] = SubjectGrant(role, tuple(sorted(set(departments))), tuple(sorted(set(groups))))
    return grants


def _https_url(value: str) -> bool:
    url = urlsplit(value)
    return url.scheme == "https" and bool(url.hostname) and url.username is None and not url.fragment


class IdentityVerifier:
    def __init__(self, settings: Settings) -> None:
        self.issuer = settings["AUTH_ISSUER"]
        self.audience = settings["AUTH_AUDIENCE"]
        self.token_type = settings["AUTH_TOKEN_TYPE"].lower()
        self.max_age = settings["AUTH_MAX_TOKEN_SECONDS"]
        self.grants = _load_grants(settings["AUTH_SUBJECT_GRANTS"])
        self.resource_policy = (
            str(settings["DATABASE_PATH"]), settings["SQL_ACCESS_POLICY"].tables, str(settings["DOCUMENT_INDEX_PATH"]),
        )
        self.client = None
        self.static_keys = ()
        url, keys = settings["AUTH_JWKS_URL"], settings["AUTH_JWKS_JSON"]
        self.configured = bool(self.issuer or self.audience or url or keys)
        if not self.configured:
            return
        if not _https_url(self.issuer) or not self.audience or bool(url) == bool(keys) or not self.token_type:
            raise ValueError("Configure an HTTPS issuer, an API audience and exactly one trusted JWKS source.")
        if url:
            if not _https_url(url):
                raise ValueError("AUTH_JWKS_URL must use HTTPS.")
            self.client = jwt.PyJWKClient(url, lifespan=60, timeout=3)
        else:
            self.static_keys = tuple(jwt.PyJWKSet.from_json(keys).keys)

    def verify(self, token: str) -> VerifiedIdentity:
        if not self.configured:
            raise HTTPException(503, "Authentication is unavailable.")
        try:
            if len(token) > 8192:
                raise jwt.InvalidTokenError
            header = jwt.get_unverified_header(token)
            token_type = header.get("typ")
            kid = header.get("kid")
            if (header.get("alg") != "RS256" or not isinstance(kid, str) or not kid or len(kid) > 128
                    or not isinstance(token_type, str)
                    or token_type.lower().removeprefix("application/") != self.token_type):
                raise jwt.InvalidTokenError
            keys = self.client.get_signing_keys() if self.client else self.static_keys
            signing_keys = [
                key for key in keys if key.key_id == kid and key.algorithm_name == "RS256"
                and key.public_key_use in (None, "sig")
            ]
            if len(signing_keys) != 1:
                raise jwt.InvalidTokenError
            claims = jwt.decode(
                token, signing_keys[0].key, algorithms=["RS256"], issuer=self.issuer, audience=self.audience,
                options={"require": ["sub", "iss", "aud", "iat", "exp"]},
            )
            subject, start, expiry = claims["sub"], claims["iat"], claims["exp"]
            if (not isinstance(subject, str) or not subject or len(subject) > 255
                    or type(start) is not int or type(expiry) is not int or not 0 < expiry - start <= self.max_age):
                raise jwt.InvalidTokenError
        except (jwt.PyJWKClientError, jwt.PyJWKSetError) as exc:
            raise HTTPException(503, "Authentication is temporarily unavailable.") from exc
        except (jwt.PyJWTError, TypeError, ValueError, OverflowError) as exc:
            raise unauthorized() from exc

        grant = self.grants.get(subject)
        if grant is None:
            raise HTTPException(403, "Access is not assigned to this account.")
        user = self._digest((self.issuer, subject))
        scope = self._digest((user, grant.role, grant.department_ids, grant.groups, self.resource_policy))
        return VerifiedIdentity(subject, scope, grant, (f"user:{user}", *grant.groups), expiry)

    @staticmethod
    def _digest(parts: tuple) -> str:
        return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()


def verify_identity(
    request: Request, credential: Annotated[HTTPAuthorizationCredentials | None, Security(_bearer)],
) -> VerifiedIdentity:
    if credential is None:
        raise unauthorized()
    return request.app.state.identity_verifier.verify(credential.credentials)


def session_scope(identity: VerifiedIdentity, workspace_id: str) -> str:
    """Bind a client workspace identifier to the server-verified identity scope."""
    return f"{identity.scope}:{workspace_id}"


def sql_policy_for_identity(policy: SqlAccessPolicy, identity: VerifiedIdentity) -> SqlAccessPolicy:
    """Resolve the server-owned SQL access policy for a verified identity."""
    if identity.grant.role == "data_admin":
        return policy
    if identity.grant.role == "department_analyst":
        return policy.for_departments(identity.grant.department_ids)
    raise HTTPException(403, "SQL access is not permitted for this account.")


Authenticated = Annotated[VerifiedIdentity, Depends(verify_identity)]
