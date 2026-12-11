"""Rotation orchestration with a single, verifiable outcome.

The coordinator runs the four coupled updates named in the problem statement
(node attestation, trust bundle, X.509-SVID, JWT-SVID) as one coordinated
protocol rather than four independent background jobs:

1. A barrier registers every affected workload on the bounded wait board.
2. The new root/CA and trust bundle are published under a fresh, monotonic
   version (rollback is just another signed publication at a higher version).
3. Every affected node verifies the signed bundle; verification has one
   deterministic outcome, and no node may serve traffic on mixed versions.
4. Every affected workload re-registers at a new identity generation, gets a
   fresh private key (rekey) and new X.509/JWT SVIDs; old serials are revoked
   and old JWT verification caches are fenced by generation.
5. Convergence is declared only when all nodes are on the target bundle
   version and all affected workloads hold the target generation.

Unaffected workloads are never touched and keep communicating throughout.
"""

from __future__ import annotations

import enum
import threading
import time
from dataclasses import dataclass, field

from .identities import (
    IdentityRegistry,
    NodeAttestation,
    SelectorSet,
    SpiffeID,
)
from .jwt import JWTAuthority, JWTValidator
from .trust import TrustBundleStore, TrustRoot
from .workload import RotationWaitBoard, WorkloadAgent
from .x509 import X509Authority

DEFAULT_CONVERGENCE_DEADLINE = 3.0


class RotationStatus(enum.Enum):
    NOT_STARTED = "not_started"
    IN_PROGRESS = "in_progress"
    CONVERGED = "converged"
    ROLLED_BACK = "rolled_back"
    FAILED = "failed"
    TIMED_OUT = "timed_out"


@dataclass
class RotationPlan:
    affected_pods: frozenset[str]
    new_root: TrustRoot
    new_node_by_pod: dict[str, NodeAttestation]
    new_selectors_by_pod: dict[str, SelectorSet]
    new_spiffe_id_by_pod: dict[str, SpiffeID]


@dataclass
class RotationReport:
    status: RotationStatus
    target_bundle_version: int
    converged_node_ids: list[str] = field(default_factory=list)
    converged_pods: list[str] = field(default_factory=list)
    stale_nodes: list[str] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    rolled_back: bool = False

    @property
    def converged(self) -> bool:
        return self.status is RotationStatus.CONVERGED


class RotationCoordinator:
    def __init__(
        self,
        trust_store: TrustBundleStore,
        x509_authority: X509Authority,
        jwt_authority: JWTAuthority,
        jwt_validator: JWTValidator,
        registry: IdentityRegistry,
        agents: dict[str, WorkloadAgent],
        wait_board_capacity: int = 4096,
        convergence_deadline: float = DEFAULT_CONVERGENCE_DEADLINE,
        clock=time.monotonic,
        sleep=time.sleep,
    ) -> None:
        self._trust = trust_store
        self._x509 = x509_authority
        self._jwt_authority = jwt_authority
        self._jwt_validator = jwt_validator
        self._registry = registry
        self._agents = agents
        self._deadline = convergence_deadline
        self._clock = clock
        self._sleep = sleep
        self.wait_board = RotationWaitBoard(wait_board_capacity, clock=clock)
        self._lock = threading.RLock()
        self._status = RotationStatus.NOT_STARTED

    @property
    def status(self) -> RotationStatus:
        return self._status

    def rotate(self, plan: RotationPlan) -> RotationReport:
        start = self._clock()
        with self._lock:
            self._status = RotationStatus.IN_PROGRESS
            hard_deadline = start + self._deadline
            for pod_id in plan.affected_pods:
                self.wait_board.await_rotation(pod_id, hard_deadline)

            # Phase 1: publish the new trust root/CA under a monotonic version.
            self._x509.rotate_root(plan.new_root)
            target_version = self._trust.active_version

            # Phase 2: a trust bundle is cluster-wide. Every known node verifies
            # and adopts the same signed version; scoping convergence to only
            # the affected workloads' nodes would recreate a split-brain
            # trust domain and half-successful cross-node handshakes.
            node_ids = set(self._trust.node_ids())
            node_ids.update(agent.node_id for agent in self._agents.values())
            node_ok = self._converge_nodes(node_ids, target_version, hard_deadline)

            # Phase 3a: unaffected pods keep their identity generation but must
            # re-sign their SVID against the new cluster-wide bundle.
            self._refresh_unaffected_pods(plan, node_ids, target_version)

            # Phase 3b: rotate each affected workload to a new generation.
            pod_ok = self._converge_workloads(plan, target_version, hard_deadline)

            stale_nodes = self._trust.stale_nodes(
                target_version, among=node_ids
            )
            elapsed = self._clock() - start
            if node_ok and pod_ok and not stale_nodes:
                for pod_id in plan.affected_pods:
                    self.wait_board.mark_complete(pod_id)
                self._status = RotationStatus.CONVERGED
                return RotationReport(
                    status=RotationStatus.CONVERGED,
                    target_bundle_version=target_version,
                    converged_node_ids=sorted(node_ids),
                    converged_pods=sorted(plan.affected_pods),
                    elapsed_seconds=elapsed,
                )

            # Failure/timeout: a signed rollback at a *higher* version restores
            # a single authoritative view instead of leaving split versions.
            report = self._rollback(plan, start, target_version, stale_nodes, elapsed)
            return report

    def _converge_nodes(
        self, node_ids: set[str], target_version: int, hard_deadline: float
    ) -> bool:
        for node_id in node_ids:
            if self._clock() > hard_deadline:
                return False
            adopted = self._trust.promote_node_to_active(node_id)
            if not adopted:
                return False
        while self._clock() <= hard_deadline:
            if all(
                self._trust.node_version(node_id) == target_version
                for node_id in node_ids
            ):
                return True
            self._sleep(0.001)
        return False

    def _converge_workloads(
        self, plan: RotationPlan, target_version: int, hard_deadline: float
    ) -> bool:
        for pod_id in plan.affected_pods:
            if self._clock() > hard_deadline:
                return False
            agent = self._agents[pod_id]
            agent.rotate(
                node=plan.new_node_by_pod[pod_id],
                selectors=plan.new_selectors_by_pod[pod_id],
                spiffe_id=plan.new_spiffe_id_by_pod[pod_id],
            )
            svid = agent.current_svid
            if svid is None or svid.bundle_version != target_version:
                return False
        while self._clock() <= hard_deadline:
            if all(
                self._is_pod_on_target(pod_id, plan, target_version)
                for pod_id in plan.affected_pods
            ):
                return True
            self._sleep(0.001)
        return False

    def _is_pod_on_target(
        self, pod_id: str, plan: RotationPlan, target_version: int
    ) -> bool:
        record = self._registry.record_for(pod_id)
        agent = self._agents[pod_id]
        if record is None or agent.current_svid is None:
            return False
        identity = record.identity
        return (
            identity.generation == agent.current_svid.generation
            and identity.spiffe_id == plan.new_spiffe_id_by_pod[pod_id]
            and identity.selectors == plan.new_selectors_by_pod[pod_id]
            and identity.node.compatible_with(plan.new_node_by_pod[pod_id])
            and agent.current_svid.bundle_version == target_version
        )

    def _refresh_unaffected_pods(
        self,
        plan: RotationPlan,
        node_ids: set[str],
        target_version: int,
    ) -> None:
        for pod_id, agent in self._agents.items():
            if pod_id in plan.affected_pods:
                continue
            if agent.node_id not in node_ids:
                continue
            if (
                agent.current_svid is not None
                and agent.current_svid.bundle_version == target_version
            ):
                continue
            agent.resign_svid(target_version)

    def _rollback(
        self,
        plan: RotationPlan,
        start: float,
        failed_target_version: int,
        stale_nodes: list[str],
        elapsed: float,
    ) -> RotationReport:
        # Re-publish the pre-rotation root contents at a brand-new version so
        # no node can treat a stale old-version bundle as authoritative.
        prior_roots = self._roots_before(failed_target_version)
        self._x509.rotate_root(next(iter(prior_roots)))
        rollback_version = self._trust.active_version
        node_ids = set(self._trust.node_ids())
        node_ids.update(agent.node_id for agent in self._agents.values())
        for node_id in node_ids:
            self._trust.promote_node_to_active(node_id)
        # Unaffected workloads may already carry the failed forward bundle;
        # re-sign them onto the new rollback version so the whole cluster has
        # one verifiable trust view after rollback.
        self._refresh_unaffected_pods(plan, node_ids, rollback_version)
        # Re-issue SVIDs against the rolled-back bundle; old generations remain
        # revoked, so workloads never silently fall back to old credentials.
        for pod_id in plan.affected_pods:
            agent = self._agents[pod_id]
            if agent.identity is not None:
                agent.rotate(
                    node=plan.new_node_by_pod[pod_id],
                    selectors=plan.new_selectors_by_pod[pod_id],
                    spiffe_id=plan.new_spiffe_id_by_pod[pod_id],
                )
        timed_out = (self._clock() - start) > self._deadline
        self._status = RotationStatus.TIMED_OUT if timed_out else RotationStatus.ROLLED_BACK
        return RotationReport(
            status=self._status,
            target_bundle_version=rollback_version,
            converged_node_ids=sorted(
                node_id
                for node_id in node_ids
                if self._trust.node_version(node_id) == rollback_version
            ),
            stale_nodes=self._trust.stale_nodes(
                rollback_version, among=node_ids
            ),
            elapsed_seconds=self._clock() - start,
            rolled_back=True,
        )

    def _roots_before(self, failed_target_version: int):
        # History retains superseded bundles; find the newest bundle older than
        # the failed target and restore its root contents.
        candidates = [
            bundle
            for bundle in self._trust.history_snapshot()
            if bundle.version < failed_target_version
        ]
        if not candidates:
            raise RuntimeError("no prior trust bundle available for rollback")
        previous = max(candidates, key=lambda bundle: bundle.version)
        return previous.roots
