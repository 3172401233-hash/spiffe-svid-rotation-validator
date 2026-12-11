import unittest

from svid_rotation import (
    IdentityRegistry,
    NodeAttestation,
    SelectorSet,
    SpiffeID,
    TrustBundleStore,
    TrustRoot,
    new_trust_root,
)


def identity_inputs(pod: str, generation_node: str = "node-1"):
    return (
        SpiffeID("example.test", f"/ws/{pod}"),
        NodeAttestation(generation_node, "aws-iid", 1),
        SelectorSet.of(("k8s", f"pod:{pod}")),
    )


class IdentityRegistryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = IdentityRegistry(capacity=4)

    def test_each_registration_bumps_generation_and_revocation_tracks_serials(self) -> None:
        spiffe_id, node, selectors = identity_inputs("pod-a")
        first = self.registry.register("pod-a", spiffe_id, node, selectors)
        second = self.registry.register("pod-a", spiffe_id, node, selectors)
        self.assertGreater(second.generation, first.generation)
        self.registry.revoke("pod-a", frozenset([77]))
        self.assertTrue(self.registry.is_revoked_serial(77))
        record = self.registry.record_for("pod-a")
        self.assertIsNotNone(record)
        self.assertEqual(record.identity.state.value, "revoked")

    def test_identical_spiffe_id_keeps_distinct_pod_records(self) -> None:
        spiffe_id = SpiffeID("example.test", "/shared")
        node = NodeAttestation("node-1", "aws-iid", 1)
        selectors = SelectorSet.of(("k8s", "ns:default"))
        self.registry.register("pod-a", spiffe_id, node, selectors)
        self.registry.register("pod-b", spiffe_id, node, selectors)
        self.assertEqual(
            sorted(self.registry.pods_for_spiffe_id(spiffe_id)), ["pod-a", "pod-b"]
        )
        records = {self.registry.record_for(pod).identity.generation for pod in ("pod-a", "pod-b")}
        self.assertEqual(len(records), 2)

    def test_registry_has_hard_capacity(self) -> None:
        from svid_rotation import CapacityError

        registry = IdentityRegistry(capacity=1)
        spiffe_id, node, selectors = identity_inputs("pod-a")
        registry.register("pod-a", spiffe_id, node, selectors)
        other = identity_inputs("pod-b")
        with self.assertRaises(CapacityError):
            registry.register("pod-b", *other)


class TrustBundleStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self.store = TrustBundleStore("example.test", new_trust_root("v1"))
        self.store.adopt_node("node-1")
        self.store.adopt_node("node-2")

    def test_rollback_uses_higher_version_never_resurrects_old_version(self) -> None:
        first_version = self.store.active_version
        v2_root = new_trust_root("v2")
        v2 = self.store.update(frozenset([v2_root]))
        self.assertGreater(v2.version, first_version)
        self.assertTrue(self.store.promote_node_to_active("node-1"))
        self.assertTrue(self.store.promote_node_to_active("node-2"))

        v1_roots = self.store.history_snapshot()[0].roots
        rolled_back = self.store.rollback(TrustRoot("v1", next(iter(v1_roots)).material))
        self.assertGreater(rolled_back.version, v2.version)
        self.assertTrue(self.store.promote_node_to_active("node-1"))
        self.assertTrue(self.store.promote_node_to_active("node-2"))
        self.assertEqual(self.store.node_version("node-1"), rolled_back.version)
        # Replaying the old v2 bundle must be rejected: versions only move up.
        self.assertFalse(self.store.distribute_to_node("node-1", v2))

    def test_unsigned_or_tampered_bundle_is_rejected_everywhere(self) -> None:
        rogue = TrustRoot("rogue", b"rogue-material")
        from svid_rotation.trust import TrustBundle, BundleStatus

        tampered = TrustBundle(
            trust_domain="example.test",
            version=self.store.active_version + 1,
            roots=frozenset([rogue]),
            manifest_signature=b"bad-signature",
            status=BundleStatus.ACTIVE,
        )
        before = self.store.node_version("node-1")
        self.assertFalse(self.store.distribute_to_node("node-1", tampered))
        self.assertEqual(self.store.node_version("node-1"), before)

    def test_convergence_predicate_detects_split_nodes(self) -> None:
        v2 = self.store.update(frozenset([new_trust_root("v2")]))
        self.store.promote_node_to_active("node-1")
        self.assertFalse(self.store.all_nodes_at_version(v2.version))
        self.assertEqual(self.store.stale_nodes(v2.version), ["node-2"])
        self.store.promote_node_to_active("node-2")
        self.assertTrue(self.store.all_nodes_at_version(v2.version))


if __name__ == "__main__":
    unittest.main()
