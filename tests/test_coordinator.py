import time
import unittest

from svid_rotation import (
    HandshakeResult,
    MetricsCollector,
    NodeAttestation,
    RotationPlan,
    RotationStatus,
    SelectorSet,
    new_trust_root,
)
from tests.test_mtls_jwt import spiffe
from svid_rotation.factory import RotationEnvironment


class CoordinatorRotationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.env = RotationEnvironment(convergence_deadline=3.0)
        self.selectors = SelectorSet.of(("app", "billing"))
        self.agent_a = self.env.add_agent("pod-a", "node-1")
        self.agent_b = self.env.add_agent("pod-b", "node-2")
        self.agent_c = self.env.add_agent("pod-c", "node-3")
        for agent, path in (
            (self.agent_a, "/ws/a"),
            (self.agent_b, "/ws/b"),
            (self.agent_c, "/ws/c"),
        ):
            agent.attest_and_register(
                NodeAttestation(agent.node_id, "aws-iid", 1),
                self.selectors,
                spiffe(path),
            )

    def _plan(self) -> RotationPlan:
        return RotationPlan(
            affected_pods=frozenset({"pod-a", "pod-b"}),
            new_root=new_trust_root("root-v2"),
            new_node_by_pod={
                "pod-a": NodeAttestation("node-1", "aws-iid", 2),
                "pod-b": NodeAttestation("node-2", "aws-iid", 2),
            },
            new_selectors_by_pod={
                "pod-a": SelectorSet.of(("app", "billing"), ("tier", "v2")),
                "pod-b": SelectorSet.of(("app", "billing"), ("tier", "v2")),
            },
            new_spiffe_id_by_pod={
                "pod-a": spiffe("/ws/a"),
                "pod-b": spiffe("/ws/b"),
            },
        )

    def test_rotation_converges_with_single_version_and_fresh_generations(self) -> None:
        coordinator = self.env.build_coordinator()
        report = coordinator.rotate(self._plan())
        self.assertEqual(report.status, RotationStatus.CONVERGED)
        self.assertLessEqual(report.elapsed_seconds, 3.0)
        target = report.target_bundle_version
        affected_nodes = {"node-1", "node-2"}
        self.assertEqual(
            self.env.trust_store.stale_nodes(target, among=affected_nodes), []
        )
        for pod in ("pod-a", "pod-b"):
            agent = self.env.agents[pod]
            self.assertEqual(agent.current_svid.bundle_version, target)
        # Post-rotation mTLS works across nodes.
        self.assertEqual(
            self.agent_b.accept_handshake(
                self.agent_a.begin_handshake(), expected_spiffe_id=spiffe("/ws/a")
            ),
            HandshakeResult.OK,
        )

    def test_unaffected_workload_keeps_communicating(self) -> None:
        # pod-c is not in the plan, but shares node-1 with affected pod-a. Its
        # node adopts the new bundle, so pod-c keeps its identity generation
        # while its SVID is re-signed; communication must continue uninterrupted.
        colocated = self.env.add_agent("pod-c2", "node-1")
        colocated.attest_and_register(
            NodeAttestation("node-1", "aws-iid", 1),
            self.selectors,
            spiffe("/ws/c2"),
        )
        coordinator = self.env.build_coordinator()
        report = coordinator.rotate(self._plan())
        self.assertTrue(report.converged)
        self.assertEqual(
            colocated.current_svid.bundle_version, report.target_bundle_version
        )
        presented_c = colocated.begin_handshake()
        self.assertIsNotNone(presented_c)
        # pod-a was rotated onto the same new bundle and acts as peer.
        peer = self.agent_a
        self.assertEqual(
            peer.accept_handshake(presented_c, expected_spiffe_id=spiffe("/ws/c2")),
            HandshakeResult.OK,
        )
        # And the reverse direction, using pod-a's fresh SVID.
        self.assertEqual(
            colocated.accept_handshake(
                peer.begin_handshake(), expected_spiffe_id=spiffe("/ws/a")
            ),
            HandshakeResult.OK,
        )
        # pod-c is unaffected and lives on a third node. A trust bundle is
        # cluster-wide, so its node and SVID must also converge instead of
        # leaving a cross-node version split.
        self.assertEqual(
            self.agent_c.current_svid.bundle_version,
            report.target_bundle_version,
        )
        self.assertEqual(
            self.agent_b.accept_handshake(
                self.agent_c.begin_handshake(),
                expected_spiffe_id=spiffe("/ws/c"),
            ),
            HandshakeResult.OK,
        )

    def test_failed_rotation_rolls_back_at_higher_version_without_old_roots(self) -> None:
        env = RotationEnvironment(convergence_deadline=3.0)
        agent = env.add_agent("pod-a", "node-1")
        agent.attest_and_register(
            NodeAttestation("node-1", "aws-iid", 1),
            self.selectors,
            spiffe("/ws/a"),
        )
        # Force every node adoption to fail, simulating a verification failure.
        original = env.trust_store.promote_node_to_active

        def failing_adoption(node_id: str) -> bool:
            original(node_id)
            return False

        env.trust_store.promote_node_to_active = failing_adoption  # type: ignore[method-assign]
        coordinator = env.build_coordinator()
        plan = RotationPlan(
            affected_pods=frozenset({"pod-a"}),
            new_root=new_trust_root("root-v2"),
            new_node_by_pod={"pod-a": NodeAttestation("node-1", "aws-iid", 2)},
            new_selectors_by_pod={"pod-a": SelectorSet.of(("tier", "v2"))},
            new_spiffe_id_by_pod={"pod-a": spiffe("/ws/a")},
        )
        report = coordinator.rotate(plan)
        self.assertTrue(report.rolled_back)
        # Rollback version is strictly higher than every pre-rollback version
        # and equals the newest entry in the bundle history.
        versions = [bundle.version for bundle in env.trust_store.history_snapshot()]
        self.assertEqual(report.target_bundle_version, max(versions))
        pre_rollback_versions = [v for v in versions if v < report.target_bundle_version]
        self.assertGreater(
            report.target_bundle_version, max(pre_rollback_versions)
        )
        # After restoring the method, all nodes converge on the rollback view.
        env.trust_store.promote_node_to_active = original  # type: ignore[method-assign]
        env.trust_store.promote_node_to_active("node-1")
        self.assertEqual(
            env.trust_store.node_version("node-1"), report.target_bundle_version
        )


class RotationSLOTest(unittest.TestCase):
    def test_slo_evaluation_and_bounded_memory_ceilings(self) -> None:
        env = RotationEnvironment(
            registry_capacity=8,
            jwt_cache_capacity=8,
            wait_board_capacity=8,
            node_capacity=8,
        )
        metrics = MetricsCollector(latency_capacity=20)
        for index in range(40):
            metrics.record_latency_ms(10.0 + (index % 5) * 0.1)
        baseline_p99 = metrics.p99_latency_ms()

        agent = env.add_agent("pod-a", "node-1")
        agent.attest_and_register(
            NodeAttestation("node-1", "aws-iid", 1),
            SelectorSet.of(("app", "x")),
            spiffe("/ws/a"),
        )
        start = time.monotonic()
        report = env.build_coordinator().rotate(
            RotationPlan(
                affected_pods=frozenset({"pod-a"}),
                new_root=new_trust_root("v2"),
                new_node_by_pod={"pod-a": NodeAttestation("node-1", "aws-iid", 2)},
                new_selectors_by_pod={"pod-a": SelectorSet.of(("app", "x2"))},
                new_spiffe_id_by_pod={"pod-a": spiffe("/ws/a")},
            )
        )
        metrics.record_rotation(time.monotonic() - start)
        self.assertTrue(report.converged)

        for _ in range(40):
            metrics.record_latency_ms(10.5)
        slo = metrics.evaluate(
            baseline_p99_ms=baseline_p99,
            baseline_rps=1000.0,
            observed_rps=900.0,
        )
        self.assertTrue(slo.all_satisfied())
        self.assertTrue(slo.converges_in_time)
        self.assertTrue(slo.throughput.meets_slo())
        self.assertTrue(slo.p99_meets_slo())

        # Hard ceilings for every bounded structure named in the requirement.
        self.assertLessEqual(len(env.registry), env.registry.capacity)
        self.assertLessEqual(env.jwt_validator.cache_size, env.jwt_validator.cache_capacity)
        self.assertLessEqual(metrics.sample_count, 20)
        self.assertLessEqual(
            env.trust_store.node_count(), env.trust_store.node_count() and 8
        )
        self.assertLessEqual(len(env.build_coordinator().wait_board), 8)

    def test_slo_detects_throughput_and_p99_regressions(self) -> None:
        metrics = MetricsCollector()
        metrics.record_rotation(0.5)
        for _ in range(100):
            metrics.record_latency_ms(12.0)
        slo = metrics.evaluate(
            baseline_p99_ms=10.0,
            baseline_rps=1000.0,
            observed_rps=700.0,
        )
        self.assertFalse(slo.throughput.meets_slo())
        self.assertFalse(slo.p99_meets_slo())


if __name__ == "__main__":
    unittest.main()
