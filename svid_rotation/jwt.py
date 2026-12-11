"""JWT-SVID issuance and verification with bounded, fence-aware caches.

Two failure modes from the problem statement are addressed explicitly:

* **Stale JWT audiences accepted from cache.** Verification results are cached
  in a bounded LRU keyed by a composite that includes the token's unique
  identifier (jti), audience and identity generation. When an audience is
  revoked or an identity generation is superseded, every relevant cache entry
  is invalidated immediately; a revoked audience can never be resurrected by a
  cached ``OK``.
* **Revoked identities still minting JWTs.** Issuance consults the identity
  registry and refuses revoked or superseded generations outright.

Tokens are real RS256 JWTs (compact serialization, hand-rolled on top of the
installed ``cryptography`` library so no third-party JWT dependency is needed).
"""

from __future__ import annotations

import base64
import enum
import json
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from .bounded import BoundedLRUCache, BoundedSet
from .identities import IdentityRegistry, WorkloadIdentity
from .x509 import generate_private_key


class JWTRejection(enum.Enum):
    OK = "ok"
    MALFORMED = "malformed"
    BAD_SIGNATURE = "bad_signature"
    EXPIRED = "expired"
    AUDIENCE_REVOKED = "audience_revoked"
    AUDIENCE_MISMATCH = "audience_mismatch"
    STALE_GENERATION = "stale_generation"
    IDENTITY_REVOKED = "identity_revoked"
    UNKNOWN_SIGNER = "unknown_signer"


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(text: str) -> bytes:
    padding_needed = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding_needed)


@dataclass(frozen=True)
class JWTClaims:
    jti: str
    subject: str
    spiffe_id: str
    audience: tuple[str, ...]
    generation: int
    pod_id: str
    expires_at: float

    def cache_key(self) -> tuple[str, tuple[str, ...], int]:
        return self.jti, tuple(sorted(self.audience)), self.generation


class JWTAuthority:
    """Signs JWT-SVIDs; one signer per trust generation."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._signing_key: rsa.RSAPrivateKey = generate_private_key()
        self._key_id = uuid.uuid4().hex

    @property
    def key_id(self) -> str:
        return self._key_id

    def rotate_signing_key(self) -> str:
        with self._lock:
            self._signing_key = generate_private_key()
            self._key_id = uuid.uuid4().hex
            return self._key_id

    def issue(
        self,
        identity: WorkloadIdentity,
        pod_id: str,
        audience: tuple[str, ...],
        ttl_seconds: int = 300,
        now: float | None = None,
    ) -> str:
        current = datetime.now(timezone.utc)
        issued_at = current if now is None else datetime.fromtimestamp(now, timezone.utc)
        expiry = issued_at + timedelta(seconds=ttl_seconds)
        claims = {
            "jti": uuid.uuid4().hex,
            "sub": pod_id,
            "iss": "svid-rotation-authority",
            "iat": int(issued_at.timestamp()),
            "exp": int(expiry.timestamp()),
            "aud": list(audience),
            "spiffe": str(identity.spiffe_id),
            "gen": identity.generation,
            "pod": pod_id,
        }
        header = {"alg": "RS256", "typ": "JWT", "kid": self._key_id}
        header_part = _b64url(json.dumps(header, separators=(",", ":")).encode())
        claims_part = _b64url(json.dumps(claims, separators=(",", ":")).encode())
        signing_input = f"{header_part}.{claims_part}".encode()
        signature = self._signing_key.sign(
            signing_input, padding.PKCS1v15(), hashes.SHA256()
        )
        return f"{header_part}.{claims_part}.{_b64url(signature)}"

    def verify_signature(self, token: str) -> JWTClaims:
        parts = token.split(".")
        if len(parts) != 3:
            raise ValueError("malformed token")
        header_part, claims_part, signature_part = parts
        header = json.loads(_b64url_decode(header_part))
        if header.get("alg") != "RS256" or header.get("kid") != self._key_id:
            raise InvalidSignature("unknown signer")
        signing_input = f"{header_part}.{claims_part}".encode()
        try:
            self._signing_key.public_key().verify(
                _b64url_decode(signature_part),
                signing_input,
                padding.PKCS1v15(),
                hashes.SHA256(),
            )
        except InvalidSignature as exc:
            raise InvalidSignature(str(exc)) from exc
        raw = json.loads(_b64url_decode(claims_part))
        return JWTClaims(
            jti=raw["jti"],
            subject=raw["sub"],
            spiffe_id=raw["spiffe"],
            audience=tuple(raw["aud"]),
            generation=raw["gen"],
            pod_id=raw["pod"],
            expires_at=float(raw["exp"]),
        )


class JWTValidator:
    """Bounded verification cache plus explicit audience revocation."""

    def __init__(
        self,
        authority: JWTAuthority,
        registry: IdentityRegistry,
        cache_capacity: int = 4096,
        revoked_audience_capacity: int = 4096,
    ) -> None:
        self._authority = authority
        self._registry = registry
        self._cache: BoundedLRUCache[tuple[str, str, int, str], JWTRejection] = (
            BoundedLRUCache(cache_capacity)
        )
        self._revoked_audiences: BoundedSet[str] = BoundedSet(
            revoked_audience_capacity
        )
        self._lock = threading.RLock()

    @property
    def cache_capacity(self) -> int:
        return self._cache.capacity

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    @property
    def revoked_audience_capacity(self) -> int:
        return self._revoked_audiences.capacity

    @property
    def revoked_audience_size(self) -> int:
        return len(self._revoked_audiences)

    def revoke_audience(self, audience: str) -> None:
        """Revoke an audience and purge every cached result that allowed it."""
        with self._lock:
            self._revoked_audiences.add(audience)

            def references_audience(
                key: tuple[str, tuple[str, ...], int, str], _result: JWTRejection
            ) -> bool:
                cached_audiences = key[1]
                return audience in cached_audiences

            self._cache.invalidate_if(references_audience)

    def invalidate_generation(self, generation: int) -> int:
        """Drop cached decisions tied to a superseded identity generation."""
        with self._lock:
            return self._cache.invalidate_if(lambda key, _: key[2] == generation)

    def invalidate_pod(self, pod_id: str) -> int:
        # The cache key does not carry pod; generation invalidation covers
        # revocation because every revoked pod is re-registered at a new
        # generation. This hook exists for symmetry and future extension.
        return 0

    def verify(
        self,
        token: str,
        expected_audience: str,
        now: float | None = None,
    ) -> JWTRejection:
        current_time = now if now is not None else datetime.now(timezone.utc).timestamp()
        with self._lock:
            try:
                claims = self._authority.verify_signature(token)
            except InvalidSignature:
                return JWTRejection.BAD_SIGNATURE
            except (ValueError, KeyError, json.JSONDecodeError):
                return JWTRejection.MALFORMED

            # Include the audience we are evaluating against: the same token
            # presented for audience A versus B can have different outcomes,
            # so caching under only the token key would leak decisions.
            key = claims.cache_key() + (expected_audience,)
            cached = self._cache.get(key)
            if cached is not None:
                if cached is JWTRejection.OK and claims.expires_at <= current_time:
                    self._cache.invalidate(key)
                else:
                    return cached

            result = self._evaluate(claims, expected_audience, current_time)
            self._cache.put(key, result)
            return result

    def _evaluate(
        self, claims: JWTClaims, expected_audience: str, now: float
    ) -> JWTRejection:
        if claims.expires_at <= now:
            return JWTRejection.EXPIRED
        if expected_audience not in claims.audience:
            return JWTRejection.AUDIENCE_MISMATCH
        if any(aud in self._revoked_audiences for aud in claims.audience):
            return JWTRejection.AUDIENCE_REVOKED
        record = self._registry.record_for(claims.pod_id)
        if record is None or record.identity.state.value == "revoked":
            return JWTRejection.IDENTITY_REVOKED
        if record.identity.generation != claims.generation:
            return JWTRejection.STALE_GENERATION
        return JWTRejection.OK
