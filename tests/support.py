from __future__ import annotations

import json
import tempfile
import time
import unittest
from functools import cache
from pathlib import Path
from unittest.mock import patch

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa

from src.storage.database import initialize_database
from src.agents.groq_client import GeneratedQuery
from src.observability.tracking import initialize_tracking_store
from src.storage.query_cache import initialize_query_cache

TEST_ISSUER = "https://idp.example.test/"
TEST_AUDIENCE = "college-text-to-sql-api"
TEST_KID = "test-key-1"
DEFAULT_GRANTS = {"admin-user": {"role": "data_admin"}}


@cache
def test_signing_keys() -> tuple[rsa.RSAPrivateKey, str]:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(private_key.public_key()))
    jwk.update({"kid": TEST_KID, "alg": "RS256", "use": "sig"})
    return private_key, json.dumps({"keys": [jwk]})


def auth_settings(grants: dict[str, dict] | None = None) -> dict[str, str]:
    _, jwks_json = test_signing_keys()
    return {
        "AUTH_ISSUER": TEST_ISSUER,
        "AUTH_AUDIENCE": TEST_AUDIENCE,
        "AUTH_JWKS_JSON": jwks_json,
        "AUTH_SUBJECT_GRANTS": json.dumps(DEFAULT_GRANTS if grants is None else grants),
    }


def issue_token(
    subject: str = "admin-user",
    *,
    ttl_seconds: int = 600,
    issuer: str = TEST_ISSUER,
    audience: str = TEST_AUDIENCE,
    kid: str = TEST_KID,
    typ: str = "at+jwt",
    algorithm: str = "RS256",
    iat: int | None = None,
    exp: int | None = None,
    key: rsa.RSAPrivateKey | str | None = None,
) -> str:
    private_key, _ = test_signing_keys()
    issued_at = int(time.time()) if iat is None else iat
    payload = {
        "sub": subject,
        "iss": issuer,
        "aud": audience,
        "iat": issued_at,
        "exp": issued_at + ttl_seconds if exp is None else exp,
    }
    headers = {"typ": typ}
    if kid:
        headers["kid"] = kid
    return jwt.encode(payload, key or private_key, algorithm=algorithm, headers=headers)


def auth_headers(subject: str = "admin-user", **kwargs) -> dict[str, str]:
    return {"Authorization": f"Bearer {issue_token(subject, **kwargs)}"}


class FakeGroq:
    def __init__(self, responses: list[str]) -> None:
        self.responses = iter(responses)
        self.requests: list[tuple[str, ...]] = []
        self.call_count = 0

    def generate_and_evaluate(self, *args: str) -> GeneratedQuery:
        self.requests.append(args)
        self.call_count += 1
        return GeneratedQuery(next(self.responses), True, "Relevant to the schema.")

class DatabaseTestCase(unittest.TestCase):
    def setUp(self) -> None:
        # Ordinary tests are offline. The semantic suite explicitly enables real local models.
        self.semantic_environment = patch.dict("os.environ", {"SEMANTIC_RETRIEVAL_ENABLED": "false"})
        self.semantic_environment.start()
        self.addCleanup(self.semantic_environment.stop)
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.database_path = self.root / "college.db"
        self.state_path = self.root / "state.db"
        initialize_database(self.database_path)
        initialize_tracking_store(self.state_path)
        initialize_query_cache(self.state_path)

    def tearDown(self) -> None:
        from src.storage.pool import close_all_pools

        close_all_pools()
        self.temp_dir.cleanup()
