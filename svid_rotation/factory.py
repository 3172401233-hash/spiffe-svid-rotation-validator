"""Wiring helper that assembles a coherent rotation environment."""

from __future__ import annotations

import os

from .coordinator import RotationCoordinator
from .identities import IdentityRegistry
from .jwt import JWTAuthority, JWTValidator
from .trust import TrustBundleStore, TrustRoot
from .workload import WorkloadAgent
from .x509 import MTLSHandshakeValidator, X509Authority


def new_trust_root(root_id: str) -> TrustRoot:
    return TrustRoot(root_id=root_id, material=os.urandom(32))


class RotationEnvironment:
    """One fully-wired set of rotation components for a trust domain."""

    def __init__(
        self,
        trust_domain: str = "example.test",
        registry_capacity: int = 4096,
        node_capacity: int = 4096,
        jwt_cache_capacity: int = 4096,
        wait_board_capacity: int = 4096,
        trust_history_capacity: int = 16,
        revoked_serial_capacity: int | None = None,
        x509_serial_capacity: int | None = None,
        jwt_revoked_audience_capacity: int = 4096,
        session_capacity: int = 256,
        convergence_deadline: float = 3.0,
        clock=None,
        sleep=None,
    ) -> None:
        import time

        clock = clock or time.monotonic
        sleep = sleep or time.sleep
        initial_root = new_trust_root("root-v1")
        self.trust_store = TrustBundleStore(
            trust_domain=trust_domain,
            initial_root=initial_root,
            node_capacity=node_capacity,
            history_capacity=trust_history_capacity,
        )
        self.registry = IdentityRegistry(
            capacity=registry_capacity,
            revoked_serial_capacity=revoked_serial_capacity,
        )
        self.x509_authority = X509Authority(
            self.trust_store,
            live_serial_capacity=x509_serial_capacity
            or max(registry_capacity, 1024),
        )
        self.jwt_authority = JWTAuthority()
        self.jwt_validator = JWTValidator(
            authority=self.jwt_authority,
            registry=self.registry,
            cache_capacity=jwt_cache_capacity,
            revoked_audience_capacity=jwt_revoked_audience_capacity,
        )
        self.mtls_validator = MTLSHandshakeValidator(
            trust_store=self.trust_store,
            registry=self.registry,
            authority=self.x509_authority,
        )
        self.agents: dict[str, WorkloadAgent] = {}
        self._clock = clock
        self._sleep = sleep
        self._wait_board_capacity = wait_board_capacity
        self._session_capacity = session_capacity
        self._convergence_deadline = convergence_deadline

    def add_agent(self, pod_id: str, node_id: str) -> WorkloadAgent:
        self.trust_store.adopt_node(node_id)
        agent = WorkloadAgent(
            pod_id=pod_id,
            node_id=node_id,
            _registry=self.registry,
            _trust=self.trust_store,
            _x509=self.x509_authority,
            _jwt_authority=self.jwt_authority,
            _mtls=self.mtls_validator,
            _jwt_validator=self.jwt_validator,
            session_capacity=self._session_capacity,
        )
        self.agents[pod_id] = agent
        return agent

    def build_coordinator(self) -> RotationCoordinator:
        return RotationCoordinator(
            trust_store=self.trust_store,
            x509_authority=self.x509_authority,
            jwt_authority=self.jwt_authority,
            jwt_validator=self.jwt_validator,
            registry=self.registry,
            agents=self.agents,
            wait_board_capacity=self._wait_board_capacity,
            convergence_deadline=self._convergence_deadline,
            clock=self._clock,
            sleep=self._sleep,
        )
