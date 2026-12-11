"""Workload identity primitives.

A workload identity binds four things that must all stay consistent:

* the node attestation the workload runs under,
* the selector set that produced its SPIFFE ID,
* the SPIFFE ID itself,
* the identity generation (bumped whenever any of the above changes).

An SVID is only valid for one exact identity generation, so a selector change
immediately fences every credential issued for the previous generation.
"""

from __future__ import annotations

import enum
import hashlib
import threading
from dataclasses import dataclass, field

from .bounded import BoundedLRUCache, CapacityError


class IdentityState(enum.Enum):
    ACTIVE = "active"
    REVOKED = "revoked"


@dataclass(frozen=True)
class NodeAttestation:
    """Attested node identity and its attestation generation.

    Re-attestation (node reboot, agent restart, attestor change) bumps
    ``generation``; every workload identity derived from an old generation is
    then stale and must be re-issued.
    """

    node_id: str
    attestation: str
    generation: int

    def compatible_with(self, other: NodeAttestation) -> bool:
        return (
            self.node_id == other.node_id
            and self.attestation == other.attestation
            and self.generation == other.generation
        )


@dataclass(frozen=True)
class SelectorSet:
    selectors: frozenset[tuple[str, str]]

    @classmethod
    def of(cls, *pairs: tuple[str, str]) -> SelectorSet:
        return cls(frozenset(pairs))

    def canonical_text(self) -> str:
        return "|".join(
            f"{key}={value}" for key, value in sorted(self.selectors)
        )

    def digest(self) -> str:
        return hashlib.sha256(self.canonical_text().encode("utf-8")).hexdigest()


def selector_digest(selectors: SelectorSet) -> str:
    return selectors.digest()


def node_binding_text(node: NodeAttestation) -> str:
    return f"{node.node_id}|{node.attestation}|{node.generation}"


def node_binding_digest(node: NodeAttestation) -> str:
    return hashlib.sha256(node_binding_text(node).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SpiffeID:
    trust_domain: str
    path: str

    def __str__(self) -> str:
        return f"spiffe://{self.trust_domain}{self.path}"


@dataclass(frozen=True)
class WorkloadIdentity:
    """Immutable binding of all identity components plus a generation."""

    spiffe_id: SpiffeID
    node: NodeAttestation
    selectors: SelectorSet
    generation: int
    state: IdentityState = IdentityState.ACTIVE

    def matches(
        self,
        node: NodeAttestation,
        selectors: SelectorSet,
        spiffe_id: SpiffeID,
        generation: int,
    ) -> bool:
        return (
            self.generation == generation
            and self.spiffe_id == spiffe_id
            and self.selectors == selectors
            and self.node.compatible_with(node)
            and self.state is IdentityState.ACTIVE
        )


@dataclass(frozen=True)
class IdentityRecord:
    identity: WorkloadIdentity
    pod_id: str
    revoked_serial_numbers: frozenset[int] = field(default_factory=frozenset)


class IdentityRegistry:
    """Bounded, thread-safe registry of current workload identities.

    A SPIFFE ID may be reused by a different pod over time, but each pod gets
    its own identity record and its own key material; the registry never merges
    two pods merely because their SPIFFE ID strings are equal.
    """

    def __init__(
        self,
        capacity: int,
        revoked_serial_capacity: int | None = None,
    ) -> None:
        self._capacity = capacity
        self._by_pod: BoundedLRUCache[str, IdentityRecord] = BoundedLRUCache(capacity)
        revoked_capacity = revoked_serial_capacity or max(capacity, 256)
        self._revoked_serials: BoundedLRUCache[int, str] = BoundedLRUCache(
            revoked_capacity
        )
        self._lock = threading.RLock()
        self._next_generation = 1

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def revoked_serial_capacity(self) -> int:
        return self._revoked_serials.capacity

    @property
    def revoked_serial_count(self) -> int:
        return len(self._revoked_serials)

    def next_generation(self) -> int:
        with self._lock:
            generation = self._next_generation
            self._next_generation += 1
            return generation

    def register(
        self,
        pod_id: str,
        spiffe_id: SpiffeID,
        node: NodeAttestation,
        selectors: SelectorSet,
    ) -> WorkloadIdentity:
        with self._lock:
            if len(self._by_pod) >= self._capacity and pod_id not in self._by_pod:
                raise CapacityError(
                    f"identity registry full: {len(self._by_pod)}/{self._capacity}"
                )
            identity = WorkloadIdentity(
                spiffe_id=spiffe_id,
                node=node,
                selectors=selectors,
                generation=self.next_generation(),
            )
            self._by_pod.put(
                pod_id,
                IdentityRecord(
                    identity, pod_id, frozenset()
                ),
            )
            return identity

    def record_for(self, pod_id: str) -> IdentityRecord | None:
        return self._by_pod.get(pod_id)

    def identity_for(self, pod_id: str) -> WorkloadIdentity | None:
        record = self._by_pod.get(pod_id)
        return record.identity if record else None

    def revoke(self, pod_id: str, revoked_serials: frozenset[int]) -> WorkloadIdentity | None:
        """Mark a pod's identity revoked and remember its dead SVID serials."""
        with self._lock:
            record = self._by_pod.get(pod_id)
            if record is None:
                return None
            for serial_number in revoked_serials:
                self._revoked_serials.put(serial_number, pod_id)
            revoked_identity = WorkloadIdentity(
                spiffe_id=record.identity.spiffe_id,
                node=record.identity.node,
                selectors=record.identity.selectors,
                generation=record.identity.generation,
                state=IdentityState.REVOKED,
            )
            self._by_pod.put(
                pod_id,
                IdentityRecord(
                    revoked_identity, pod_id, frozenset(revoked_serials)
                ),
            )
            return revoked_identity

    def is_revoked_serial(self, serial_number: int) -> bool:
        return self._revoked_serials.get(serial_number) is not None

    def pods_for_spiffe_id(self, spiffe_id: SpiffeID) -> list[str]:
        """All pods currently carrying a SPIFFE ID (normally at most one active)."""
        pods: list[str] = []
        for pod_id in self._by_pod:
            record = self._by_pod.get(pod_id)
            if record and record.identity.spiffe_id == spiffe_id:
                pods.append(pod_id)
        return pods

    def __len__(self) -> int:
        return len(self._by_pod)
