import time
import unittest

from svid_rotation import (
    CapacityError,
    HandshakeResult,
    NodeAttestation,
    RotationPlan,
    RotationStatus,
    RotationWaitBoard,
    SelectorSet,
    TrustBundleStore,
    new_trust_root,
)
from svid_rotation.factory import RotationEnvironment
from tests.test_mtls_jwt import spiffe


class WaitBoardMemoryLimitTest(unittest.TestCase):
    def test_wait_board_has_hard_capacity(self) -> None:
        clock = {"t": 0.0}
        board = RotationWaitBoard(capacity=3, clock=lambda: clock["t"])
        for index in range(3):
            board.await_rotation(f"pod-{index}", deadline=10.0)
        with self.assertRaises(CapacityError):
            board.await_rotation("pod-overflow", deadline=10.0)
        board.mark_complete("pod-0")
        board.await_rotation("pod-overflow", deadline=10.0)
        self.assertEqual(len(board), 3)


class RollbackNoResurrectionTest(unittest.TestCase):
    def test_old_root_cannot_be_authoritative_after_rollback(self) -> None:
        root_v1 = new_trust_root("v1")
        store = TrustBundleStore("example.test", root_v1)
        store.adopt_node("node-1")
        v1_version = store.active_version

        v2 = store.update(frozenset([new_trust_root("v2")]))
        store.promote_node_to_active("node-1")
        self.assertEqual(store.node_version("node-1"), v2.version)

        rolled_back = store.rollback(root_v1)
        store.promote_node_to_active("node-1")
        # Same root material, but the authoritative version is newer than v2.
        self.assertEqual(store.node_version("node-1"), rolled_back.version)
        self.assertGreater(rolled_back.version, v2.version)
        # The original v1 bundle version number is never authoritative again.
        self.assertNotEqual(store.node_version("node-1"), v1_version)
        # Replaying the historical v2 bundle is rejected.
        self.assertFalse(store.distribute_to_node("node-1", v2))


class EndToEndRotationTest(unittest.TestCase):
    def test_full_rotation_converges_well_under_three_seconds(self) -> None:
        env = RotationEnvironment(convergence_deadline=3.0)
        agents = []
        for index in range(6):
            node_id = f"node-{index}"
            agent = env.add_agent(f"pod-{index}", node_id)
            agent.attest_and_register(
                NodeAttestation(node_id, "aws-iid", 1),
                SelectorSet.of(("app", "demo")),
                spiffe(f"/ws/{index}"),
            )
            agents.append((node_id, agent))

        plan = RotationPlan(
            affected_pods=frozenset(pod for pod in env.agents),
            new_root=new_trust_root("root-v2"),
            new_node_by_pod={
                pod: NodeAttestation(agent.node_id, "aws-iid", 2)
                for pod, agent in env.agents.items()
            },
            new_selectors_by_pod={
                pod: SelectorSet.of(("app", "demo"), ("gen", "2"))
                for pod in env.agents
            },
            new_spiffe_id_by_pod={
                pod: agent.identity.spiffe_id
                for pod, agent in env.agents.items()
            },
        )
        start = time.monotonic()
        report = env.build_coordinator().rotate(plan)
        elapsed = time.monotonic() - start
        self.assertEqual(report.status, RotationStatus.CONVERGED)
        self.assertLess(elapsed, 3.0)
        self.assertLess(report.elapsed_seconds, 3.0)

        # Every cross-pod handshake on the converged cluster succeeds.
        pods = list(env.agents.values())
        for client in pods:
            for server in pods:
                if client is server:
                    continue
                presented = client.begin_handshake()
                self.assertIsNotNone(presented)
                self.assertEqual(
                    server.accept_handshake(
                        presented,
                        expected_spiffe_id=client.identity.spiffe_id,
                    ),
                    HandshakeResult.OK,
                )


class RollbackConnectivityTest(unittest.TestCase):
    def test_mtls_works_after_signed_rollback(self) -> None:
        env = RotationEnvironment(convergence_deadline=3.0)
        agent_a = env.add_agent("pod-a", "node-1")
        agent_b = env.add_agent("pod-b", "node-2")
        selectors = SelectorSet.of(("app", "demo"))
        for agent, path in ((agent_a, "/ws/a"), (agent_b, "/ws/b")):
            agent.attest_and_register(
                NodeAttestation(agent.node_id, "aws-iid", 1),
                selectors,
                spiffe(path),
            )

        # Capture pre-rotation root material, then force node adoption failure.
        prior_roots = env.trust_store.active.roots
        original = env.trust_store.promote_node_to_active

        def failing_adoption(node_id: str) -> bool:
            original(node_id)
            return False

        env.trust_store.promote_node_to_active = failing_adoption  # type: ignore[method-assign]
        plan = RotationPlan(
            affected_pods=frozenset({"pod-a", "pod-b"}),
            new_root=new_trust_root("root-v2"),
            new_node_by_pod={
                "pod-a": NodeAttestation("node-1", "aws-iid", 2),
                "pod-b": NodeAttestation("node-2", "aws-iid", 2),
            },
            new_selectors_by_pod={"pod-a": selectors, "pod-b": selectors},
            new_spiffe_id_by_pod={
                "pod-a": spiffe("/ws/a"),
                "pod-b": spiffe("/ws/b"),
            },
        )
        report = env.build_coordinator().rotate(plan)
        self.assertTrue(report.rolled_back)

        env.trust_store.promote_node_to_active = original  # type: ignore[method-assign]
        for node_id in ("node-1", "node-2"):
            env.trust_store.promote_node_to_active(node_id)
        # Rollback restored the original root contents.
        restored = env.trust_store.active.roots
        self.assertEqual(
            {root.material for root in restored},
            {root.material for root in prior_roots},
        )
        # Re-sign SVIDs onto the rollback bundle version and verify mTLS.
        for agent in (agent_a, agent_b):
            agent.resign_svid(env.trust_store.active_version)
        presented = agent_a.begin_handshake()
        self.assertEqual(
            agent_b.accept_handshake(presented, expected_spiffe_id=spiffe("/ws/a")),
            HandshakeResult.OK,
        )


    def test_rollback_refreshes_unaffected_cluster_nodes(self) -> None:
        env = RotationEnvironment(convergence_deadline=3.0)
        agent_a = env.add_agent("pod-a", "node-1")
        agent_b = env.add_agent("pod-b", "node-2")
        agent_c = env.add_agent("pod-c", "node-3")
        selectors = SelectorSet.of(("app", "demo"))
        for agent, path in (
            (agent_a, "/ws/a"),
            (agent_b, "/ws/b"),
            (agent_c, "/ws/c"),
        ):
            agent.attest_and_register(
                NodeAttestation(agent.node_id, "aws-iid", 1),
                selectors,
                spiffe(path),
            )

        original = env.trust_store.promote_node_to_active

        def failing_adoption(node_id: str) -> bool:
            original(node_id)
            return False

        env.trust_store.promote_node_to_active = failing_adoption  # type: ignore[method-assign]
        plan = RotationPlan(
            affected_pods=frozenset({"pod-a", "pod-b"}),
            new_root=new_trust_root("root-v2"),
            new_node_by_pod={
                "pod-a": NodeAttestation("node-1", "aws-iid", 2),
                "pod-b": NodeAttestation("node-2", "aws-iid", 2),
            },
            new_selectors_by_pod={
                "pod-a": selectors,
                "pod-b": selectors,
            },
            new_spiffe_id_by_pod={
                "pod-a": spiffe("/ws/a"),
                "pod-b": spiffe("/ws/b"),
            },
        )
        report = env.build_coordinator().rotate(plan)
        self.assertTrue(report.rolled_back)

        env.trust_store.promote_node_to_active = original  # type: ignore[method-assign]
        target_version = report.target_bundle_version
        self.assertEqual(env.trust_store.stale_nodes(target_version), [])
        for agent in (agent_a, agent_b, agent_c):
            self.assertEqual(agent.current_svid.bundle_version, target_version)

        handshakes = (
            (agent_a, agent_b, "/ws/a"),
            (agent_c, agent_a, "/ws/c"),
            (agent_b, agent_c, "/ws/b"),
        )
        for client, server, path in handshakes:
            result = server.accept_handshake(
                client.begin_handshake(), expected_spiffe_id=spiffe(path)
            )
            self.assertEqual(result, HandshakeResult.OK, path)


if __name__ == "__main__":
    unittest.main()
