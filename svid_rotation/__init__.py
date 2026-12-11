"""SPIFFE SVID rotation validator.

A self-contained simulation of coupled workload identity rotation: node
attestation, trust bundle, X.509-SVID and JWT-SVID updates move together under
generation fencing, monotonic trust-bundle versions and bounded caches.
"""

from .bounded import BoundedLRUCache, BoundedSet, BoundedWaitRegistry, CapacityError
from .coordinator import (
    DEFAULT_CONVERGENCE_DEADLINE,
    RotationCoordinator,
    RotationPlan,
    RotationReport,
    RotationStatus,
)
from .factory import RotationEnvironment, new_trust_root
from .identities import (
    IdentityRegistry,
    IdentityState,
    NodeAttestation,
    SelectorSet,
    SpiffeID,
    WorkloadIdentity,
)
from .jwt import JWTAuthority, JWTRejection, JWTValidator
from .metrics import MetricsCollector, RotationSLO, ThroughputWindow, percentile
from .trust import TrustBundle, TrustBundleStore, TrustRoot
from .workload import RotationWaitBoard, WorkloadAgent
from .x509 import (
    HandshakeResult,
    MTLSHandshakeValidator,
    PresentedSVID,
    X509Authority,
    generate_x509_private_key,
)
from .acceptance import run_acceptance

__all__ = [
    "BoundedLRUCache",
    "BoundedSet",
    "BoundedWaitRegistry",
    "CapacityError",
    "DEFAULT_CONVERGENCE_DEADLINE",
    "generate_x509_private_key",
    "HandshakeResult",
    "IdentityRegistry",
    "IdentityState",
    "JWTAuthority",
    "JWTRejection",
    "JWTValidator",
    "MetricsCollector",
    "MTLSHandshakeValidator",
    "NodeAttestation",
    "PresentedSVID",
    "RotationCoordinator",
    "RotationEnvironment",
    "RotationPlan",
    "RotationReport",
    "RotationSLO",
    "RotationStatus",
    "RotationWaitBoard",
    "run_acceptance",
    "SelectorSet",
    "SpiffeID",
    "ThroughputWindow",
    "TrustBundle",
    "TrustBundleStore",
    "TrustRoot",
    "WorkloadAgent",
    "WorkloadIdentity",
    "X509Authority",
    "new_trust_root",
    "percentile",
]
