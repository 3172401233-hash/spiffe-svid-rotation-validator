"""Trust roots and trust bundle management.

Trust bundle updates are the classic source of split-brain: some nodes still
verify against the old root while others only accept the new one, producing
connections that succeed in one direction and fail in the other.

The model here prevents that with two rules:

1. **Monotonic bundle versions.** Every published bundle gets a strictly
   increasing version number, including rollbacks. A rollback re-publishes the
   *contents* of an older root under a brand-new version, so an old root can
   never be "resurrected" as the current state and every node can tell which
   copy is authoritative.
2. **Single verified outcome.** A node only activates a bundle after
   verifying its signed manifest against the already-trusted root. Verification
   either succeeds for every honest node or fails for every node; there is no
   partially-trusted view, and handshakes pin the exact bundle version so a
   node on version N cannot authenticate a peer presenting version M != N.
"""

from __future__ import annotations

import enum
import hashlib
import hmac
import threading
from dataclasses import dataclass

from .bounded import BoundedLRUCache
from .identities import SpiffeID


class BundleStatus(enum.Enum):
    PENDING = "pending"
    ACTIVE = "active"
    SUPERSEDED = "superseded"


@dataclass(frozen=True)
class TrustRoot:
    """A self-contained simulated root of trust.

    The key material is a random token rather than a real X.509 key: it plays
    the same role for chain verification and manifest signing while keeping
    the simulation fast and deterministic.
    """

    root_id: str
    material: bytes

    def fingerprint(self) -> str:
        return hashlib.sha256(self.material).hexdigest()


@dataclass(frozen=True)
class TrustBundle:
    trust_domain: str
    version: int
    roots: frozenset[TrustRoot]
    manifest_signature: bytes
    status: BundleStatus = BundleStatus.ACTIVE

    def contains(self, root: TrustRoot) -> bool:
        return any(existing.material == root.material for existing in self.roots)

    def root_fingerprints(self) -> frozenset[str]:
        return frozenset(root.fingerprint() for root in self.roots)


def _sign(roots: frozenset[TrustRoot], signing_material: bytes, version: int) -> bytes:
    digest = hashlib.sha256()
    digest.update(version.to_bytes(8, "big"))
    for root in sorted(roots, key=lambda item: item.root_id):
        digest.update(root.root_id.encode())
        digest.update(root.material)
    return hmac.new(signing_material, digest.digest(), hashlib.sha256).digest()


@dataclass
class _NodeView:
    version: int
    bundle: TrustBundle


class TrustBundleStore:
    """Authoritative publisher and per-node verifier of trust bundles."""

    def __init__(
        self,
        trust_domain: str,
        initial_root: TrustRoot,
        node_capacity: int = 4096,
        history_capacity: int = 16,
    ) -> None:
        self.trust_domain = trust_domain
        self._signing_material = initial_root.material
        self._lock = threading.RLock()
        self._version = 0
        self._history: BoundedLRUCache[int, TrustBundle] = BoundedLRUCache(
            history_capacity
        )
        initial = self._publish(frozenset([initial_root]))
        self._active = initial
        self._node_views: BoundedLRUCache[str, _NodeView] = BoundedLRUCache(
            node_capacity
        )

    def _publish(self, roots: frozenset[TrustRoot]) -> TrustBundle:
        self._version += 1
        bundle = TrustBundle(
            trust_domain=self.trust_domain,
            version=self._version,
            roots=roots,
            manifest_signature=_sign(roots, self._signing_material, self._version),
        )
        self._history.put(bundle.version, bundle)
        return bundle

    @property
    def active_version(self) -> int:
        return self._active.version

    @property
    def node_capacity(self) -> int:
        return self._node_views.capacity

    @property
    def history_capacity(self) -> int:
        return self._history.capacity

    @property
    def active(self) -> TrustBundle:
        return self._active

    def _verify_manifest(self, bundle: TrustBundle) -> bool:
        expected = _sign(bundle.roots, self._signing_material, bundle.version)
        return hmac.compare_digest(expected, bundle.manifest_signature)

    def update(self, new_roots: frozenset[TrustRoot]) -> TrustBundle:
        """Publish a new bundle under a fresh, higher version."""
        with self._lock:
            superseded = TrustBundle(
                trust_domain=self._active.trust_domain,
                version=self._active.version,
                roots=self._active.roots,
                manifest_signature=self._active.manifest_signature,
                status=BundleStatus.SUPERSEDED,
            )
            self._history.put(superseded.version, superseded)
            self._active = self._publish(new_roots)
            return self._active

    def rollback(self, target: TrustRoot | TrustBundle) -> TrustBundle:
        """Roll back root *contents* but never the version number.

        A rollback is an ordinary signed publication at a new, higher version,
        so nodes that already moved forward cannot mistake the restored old
        root for an authoritative old-version bundle.
        """
        roots = target.roots if isinstance(target, TrustBundle) else frozenset([target])
        with self._lock:
            return self.update(roots)

    def adopt_node(self, node_id: str) -> TrustBundle:
        """A node bootstraps trust from the currently active bundle."""
        with self._lock:
            view = _NodeView(self._active.version, self._active)
            self._node_views.put(node_id, view)
            return self._active

    def distribute_to_node(self, node_id: str, bundle: TrustBundle) -> bool:
        """Verify then activate a bundle on a node.

        Returns the single verification result. Honest nodes all derive the
        same answer from the same signed manifest, eliminating half-trusted
        views; an invalid bundle leaves the node's current view untouched.
        """
        with self._lock:
            current = self._node_views.get(node_id)
            if current is not None and bundle.version <= current.version:
                return False
            if not self._verify_manifest(bundle):
                return False
            self._node_views.put(node_id, _NodeView(bundle.version, bundle))
            return True

    def promote_node_to_active(self, node_id: str) -> bool:
        with self._lock:
            return self.distribute_to_node(node_id, self._active)

    def node_version(self, node_id: str) -> int | None:
        view = self._node_views.get(node_id)
        return view.version if view else None

    def node_ids(self) -> list[str]:
        with self._lock:
            return list(self._node_views)

    def node_bundle(self, node_id: str) -> TrustBundle | None:
        view = self._node_views.get(node_id)
        return view.bundle if view else None

    def all_nodes_at_version(self, version: int) -> bool:
        """Convergence predicate used by the rotation coordinator."""
        with self._lock:
            for node_id in self._node_views:
                view = self._node_views.get(node_id)
                if view is None or view.version != version:
                    return False
            return len(self._node_views) > 0

    def stale_nodes(self, version: int, among: set[str] | None = None) -> list[str]:
        stale: list[str] = []
        for node_id in self._node_views:
            if among is not None and node_id not in among:
                continue
            view = self._node_views.get(node_id)
            if view is None or view.version != version:
                stale.append(node_id)
        return stale

    def verify_chain_against(self, node_id: str, chain_root: TrustRoot) -> bool:
        """Verify a presented chain root against the node's *current* bundle."""
        view = self._node_views.get(node_id)
        if view is None:
            return False
        return view.bundle.contains(chain_root)

    def domain_of(self, spiffe_id: SpiffeID) -> bool:
        return spiffe_id.trust_domain == self.trust_domain

    def history_snapshot(self) -> list[TrustBundle]:
        bundles: list[TrustBundle] = []
        for version in self._history:
            bundle = self._history.get(version)
            if bundle is not None:
                bundles.append(bundle)
        if self._active not in bundles:
            bundles.append(self._active)
        return bundles

    def node_count(self) -> int:
        return len(self._node_views)

    def history_count(self) -> int:
        return len(self._history)
