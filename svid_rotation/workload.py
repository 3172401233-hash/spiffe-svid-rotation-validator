"""Per-workload agents holding SVID material and live sessions.

Two isolation guarantees live here:

* **No key or session sharing between pods, even with identical SPIFFE IDs.**
  Each :class:`WorkloadAgent` generates and retains its own private key and
  its own session table; nothing is keyed solely by SPIFFE ID.
* **Revoked identities cannot open new connections.** ``begin_handshake``
  only presents the current, un-revoked SVID at the current bundle version.
  Existing sessions are tracked separately and are torn down on revocation.
"""

from __future__ import annotations

import enum
import itertools
import threading
from dataclasses import dataclass

from .bounded import BoundedLRUCache, BoundedWaitRegistry, CapacityError
from .identities import (
    IdentityRegistry,
    NodeAttestation,
    SelectorSet,
    SpiffeID,
    WorkloadIdentity,
)
from .jwt import JWTAuthority, JWTRejection, JWTValidator
from .trust import TrustBundleStore
from .x509 import (
    HandshakeResult,
    IssuedSVID,
    MTLSHandshakeValidator,
    PresentedSVID,
    X509Authority,
    generate_x509_private_key,
)


class RotationPhase(enum.Enum):
    IDLE = "idle"
    AWAITING_ROTATION = "awaiting_rotation"
    ROTATED = "rotated"


@dataclass(frozen=True)
class Session:
    session_id: int
    peer_pod: str
    bundle_version: int
    generation: int


@dataclass
class WorkloadAgent:
    pod_id: str
    node_id: str
    _registry: IdentityRegistry
    _trust: TrustBundleStore
    _x509: X509Authority
    _jwt_authority: JWTAuthority
    _mtls: MTLSHandshakeValidator
    _jwt_validator: JWTValidator
    session_capacity: int = 256

    def __post_init__(self) -> None:
        self._lock = threading.RLock()
        self._private_key = generate_x509_private_key()
        self._identity: WorkloadIdentity | None = None
        self._current_svid: IssuedSVID | None = None
        self._sessions: BoundedLRUCache[int, Session] = BoundedLRUCache(
            self.session_capacity
        )
        self._session_ids = itertools.count(1)
        self.phase = RotationPhase.IDLE

    @property
    def identity(self) -> WorkloadIdentity | None:
        return self._identity

    @property
    def current_svid(self) -> IssuedSVID | None:
        return self._current_svid

    @property
    def private_key_fingerprint(self) -> str:
        from cryptography.hazmat.primitives import serialization
        import hashlib

        der = self._private_key.private_bytes(
            encoding=serialization.Encoding.DER,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
        return hashlib.sha256(der).hexdigest()

    def attest_and_register(
        self,
        node: NodeAttestation,
        selectors: SelectorSet,
        spiffe_id: SpiffeID,
    ) -> WorkloadIdentity:
        with self._lock:
            identity = self._registry.register(
                self.pod_id, spiffe_id, node, selectors
            )
            self._identity = identity
            self._mint_svid()
            self.phase = RotationPhase.IDLE
            return identity

    def _mint_svid(self) -> IssuedSVID:
        assert self._identity is not None
        bundle_version = self._trust.node_version(self.node_id)
        if bundle_version is None:
            bundle_version = self._trust.active_version
        issued = self._x509.issue_svid(
            identity=self._identity,
            pod_id=self.pod_id,
            workload_key=self._private_key,
            bundle_version=bundle_version,
        )
        self._current_svid = issued
        return issued

    def resign_svid(self, bundle_version: int) -> IssuedSVID:
        """Re-sign an SVID for a new bundle without changing identity.

        Used for workloads untouched by an identity rotation whose node still
        adopted a new trust bundle: their generation/selectors stay identical,
        only the certificate and bundle version move.
        """
        with self._lock:
            assert self._identity is not None
            old_serials = self._collect_old_serials()
            if old_serials:
                self._x509.revoke_serials(
                    self.pod_id, frozenset(old_serials)
                )
            issued = self._x509.issue_svid(
                identity=self._identity,
                pod_id=self.pod_id,
                workload_key=self._private_key,
                bundle_version=bundle_version,
            )
            self._current_svid = issued
            self._close_stale_sessions()
            return issued

    def rotate(
        self,
        node: NodeAttestation,
        selectors: SelectorSet,
        spiffe_id: SpiffeID,
        rekey: bool = True,
    ) -> tuple[WorkloadIdentity, IssuedSVID]:
        """Re-register at a new generation and replace all credential material.

        Old SVID serials are handed to the registry/authority for revocation,
        and every session built on the old generation is closed.
        """
        with self._lock:
            old_serials = self._collect_old_serials()
            old_generation = (
                self._identity.generation if self._identity is not None else None
            )
            # Revoke the *previous* record before registering the new
            # generation, otherwise the revoke would poison the fresh record.
            if old_serials:
                self._registry.revoke(self.pod_id, frozenset(old_serials))
                self._x509.revoke_serials(self.pod_id, frozenset(old_serials))
            if rekey:
                self._private_key = generate_x509_private_key()
            identity = self._registry.register(
                self.pod_id, spiffe_id, node, selectors
            )
            self._identity = identity
            if old_generation is not None:
                self._jwt_validator.invalidate_generation(old_generation)
            issued = self._mint_svid()
            self._close_stale_sessions()
            self.phase = RotationPhase.ROTATED
            return identity, issued

    def _collect_old_serials(self) -> list[int]:
        if self._current_svid is None:
            return []
        return [self._current_svid.serial_number]

    def _close_stale_sessions(self) -> None:
        assert self._current_svid is not None
        current_generation = self._current_svid.generation
        stale: list[int] = []
        for session_id in list(self._sessions):
            session = self._sessions.get(session_id)
            if session is not None and session.generation != current_generation:
                stale.append(session_id)
        for session_id in stale:
            self._sessions.invalidate(session_id)

    def revoke(self) -> None:
        """Administrative revocation: no new connections or JWTs afterwards."""
        with self._lock:
            old_serials = self._collect_old_serials()
            if old_serials:
                self._registry.revoke(self.pod_id, frozenset(old_serials))
                self._x509.revoke_serials(self.pod_id, frozenset(old_serials))
            self._sessions.clear()
            self._current_svid = None
            if self._identity is not None:
                self._jwt_validator.invalidate_generation(self._identity.generation)

    def begin_handshake(self) -> PresentedSVID | None:
        """Return material for a new outbound mTLS handshake, or ``None``.

        Returns ``None`` when the workload has no live credential (revoked),
        which is the local fail-closed gate preventing revoked identities from
        establishing new connections.
        """
        with self._lock:
            if self._current_svid is None or self._identity is None:
                return None
            record = self._registry.record_for(self.pod_id)
            if record is None or record.identity.state.value == "revoked":
                return None
            if record.identity.generation != self._identity.generation:
                return None
            return PresentedSVID(
                certificate=self._current_svid.certificate,
                bundle_version=self._current_svid.bundle_version,
                identity=self._identity,
                pod_id=self.pod_id,
            )

    def accept_handshake(
        self, presented: PresentedSVID, expected_spiffe_id: SpiffeID | None = None
    ) -> HandshakeResult:
        return self._mtls.validate(
            verifying_node_id=self.node_id,
            presented=presented,
            expected_spiffe_id=expected_spiffe_id,
        )

    def open_session(
        self,
        peer_pod: str,
        presented: PresentedSVID,
        expected_spiffe_id: SpiffeID | None = None,
    ) -> Session | None:
        """Open a session only after a successful mTLS handshake.

        Validation is repeated here rather than trusted from the caller so a
        failed/stale/revoked presentation can never turn into a live session.
        """
        result = self.accept_handshake(
            presented, expected_spiffe_id=expected_spiffe_id
        )
        if result is not HandshakeResult.OK:
            return None
        with self._lock:
            if self._current_svid is None:
                return None
            session = Session(
                session_id=next(self._session_ids),
                peer_pod=peer_pod,
                bundle_version=presented.bundle_version,
                generation=presented.identity.generation,
            )
            try:
                self._sessions.put(session.session_id, session)
            except CapacityError:
                return None
            return session

    def active_session_count(self) -> int:
        return len(self._sessions)

    def issue_jwt(self, audience: tuple[str, ...], ttl_seconds: int = 300) -> str | None:
        with self._lock:
            if self._identity is None:
                return None
            record = self._registry.record_for(self.pod_id)
            if record is None or record.identity.state.value == "revoked":
                return None
            if record.identity.generation != self._identity.generation:
                return None
            return self._jwt_authority.issue(
                identity=self._identity,
                pod_id=self.pod_id,
                audience=audience,
                ttl_seconds=ttl_seconds,
            )

    def verify_jwt(
        self, token: str, expected_audience: str, now: float | None = None
    ) -> JWTRejection:
        return self._jwt_validator.verify(token, expected_audience, now=now)


@dataclass
class WaitEntry:
    pod_id: str
    phase: RotationPhase
    deadline: float


class RotationWaitBoard:
    """Bounded board of workloads blocked waiting for rotation completion."""

    def __init__(self, capacity: int, clock) -> None:
        self._registry: BoundedWaitRegistry[str, WaitEntry] = BoundedWaitRegistry(
            capacity, clock=clock
        )

    def await_rotation(self, pod_id: str, deadline: float) -> None:
        self._registry.register(
            pod_id,
            WaitEntry(pod_id, RotationPhase.AWAITING_ROTATION, deadline),
            deadline,
        )

    def mark_complete(self, pod_id: str) -> WaitEntry | None:
        return self._registry.complete(pod_id)

    def reap(self) -> int:
        return self._registry.reap_expired()

    def waiting(self) -> list[WaitEntry]:
        return self._registry.values()

    def __len__(self) -> int:
        return len(self._registry)

    @property
    def capacity(self) -> int:
        return self._registry.capacity
