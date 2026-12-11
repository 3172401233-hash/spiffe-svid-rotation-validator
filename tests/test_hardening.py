import json
import unittest
from dataclasses import replace

from svid_rotation import (
    HandshakeResult,
    IdentityRegistry,
    NodeAttestation,
    PresentedSVID,
    RotationEnvironment,
    SelectorSet,
    SpiffeID,
    TrustBundleStore,
    X509Authority,
    generate_x509_private_key,
    new_trust_root,
)
from svid_rotation.acceptance import run_acceptance


class CertificateBindingHardeningTest(unittest.TestCase):
    def setUp(self) -> None:
        self.env = RotationEnvironment()
        self.node = NodeAttestation("node-1", "aws-iid", 1)
        self.selectors = SelectorSet.of(("app", "billing"))
        self.spiffe_id = SpiffeID("example.test", "/ws/a")
        self.agent = self.env.add_agent("pod-a", "node-1")
        self.agent.attest_and_register(self.node, self.selectors, self.spiffe_id)

    def test_expired_certificate_is_rejected(self) -> None:
        identity = self.agent.identity
        self.assertIsNotNone(identity)
        expired = self.env.x509_authority.issue_svid(
            identity=identity,
            pod_id="pod-a",
            workload_key=self.agent._private_key,
            bundle_version=self.env.trust_store.node_version("node-1"),
            ttl_seconds=0,
        )
        presented = PresentedSVID(
            certificate=expired.certificate,
            bundle_version=expired.bundle_version,
            identity=identity,
            pod_id="pod-a",
        )
        result = self.agent.accept_handshake(presented)
        self.assertEqual(result, HandshakeResult.CERT_EXPIRED)

    def test_selector_binding_in_certificate_is_enforced(self) -> None:
        presented = self.agent.begin_handshake()
        self.assertIsNotNone(presented)
        forged_identity = replace(
            presented.identity,
            selectors=SelectorSet.of(("app", "different")),
        )
        forged = replace(presented, identity=forged_identity)
        result = self.agent.accept_handshake(forged)
        self.assertEqual(result, HandshakeResult.SELECTOR_MISMATCH)

    def test_pod_extension_is_authoritative(self) -> None:
        presented = self.agent.begin_handshake()
        self.assertIsNotNone(presented)
        forged = replace(presented, pod_id="other-pod")
        result = self.agent.accept_handshake(forged)
        self.assertEqual(result, HandshakeResult.POD_MISMATCH)


class SerialLedgerCapacityTest(unittest.TestCase):
    def test_registry_revoked_serial_index_is_bounded(self) -> None:
        registry = IdentityRegistry(capacity=1, revoked_serial_capacity=2)
        registry.register(
            "pod-a",
            SpiffeID("example.test", "/a"),
            NodeAttestation("node-1", "aws-iid", 1),
            SelectorSet.of(),
        )
        registry.revoke("pod-a", frozenset({10, 11, 12}))
        self.assertLessEqual(registry.revoked_serial_count, 2)
        self.assertEqual(registry.revoked_serial_capacity, 2)
        self.assertTrue(registry.is_revoked_serial(12))

    def test_x509_live_serial_index_is_bounded_and_pod_scoped(self) -> None:
        store = TrustBundleStore("example.test", new_trust_root("root-v1"))
        authority = X509Authority(store, live_serial_capacity=2)
        registry = IdentityRegistry(capacity=1)
        identity = registry.register(
            "pod-a",
            SpiffeID("example.test", "/a"),
            NodeAttestation("node-1", "aws-iid", 1),
            SelectorSet.of(),
        )
        key = generate_x509_private_key()
        issued = [
            authority.issue_svid(identity, "pod-a", key, bundle_version=1)
            for _ in range(3)
        ]
        self.assertLessEqual(authority.live_serial_count, 2)
        self.assertFalse(authority.is_live_serial("pod-a", issued[0].serial_number))
        self.assertTrue(authority.is_live_serial("pod-a", issued[-1].serial_number))
        self.assertFalse(authority.is_live_serial("pod-b", issued[-1].serial_number))


class AcceptanceReportTest(unittest.TestCase):
    def test_small_acceptance_meets_all_operational_checks(self) -> None:
        report = run_acceptance(
            agent_count=4,
            affected_count=2,
            requests_per_benchmark=120,
        )
        # Timing-ratio thresholds are measured by the standalone acceptance CLI
        # with a larger sample. In the unit suite, scheduling noise on a shared
        # CI host makes a tiny P99 sample too flaky; here we guard the wiring,
        # security invariants, convergence and memory ceilings.
        performance_checks = {
            "throughput_at_least_80_percent",
            "p99_growth_at_most_10_percent",
        }
        functional_checks = {
            name: passed
            for name, passed in report["checks"].items()
            if name not in performance_checks
        }
        if not all(functional_checks.values()):
            self.fail(json.dumps(functional_checks, indent=2, sort_keys=True))
        self.assertLessEqual(
            report["rotation"]["report_elapsed_seconds"], 3.0
        )
        self.assertIn("throughput_ratio", report["slo"])
        self.assertIn("p99_growth_ratio", report["slo"])
        self.assertTrue(report["checks"]["all_memory_structures_have_hard_limits"])


if __name__ == "__main__":
    unittest.main()
