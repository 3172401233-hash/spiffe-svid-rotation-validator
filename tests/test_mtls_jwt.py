import unittest

from svid_rotation import (
    HandshakeResult,
    JWTRejection,
    NodeAttestation,
    RotationEnvironment,
    SelectorSet,
    SpiffeID,
    new_trust_root,
)


def spiffe(path: str) -> SpiffeID:
    return SpiffeID("example.test", path)


class MTLSRotationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.env = RotationEnvironment()
        self.node_a = NodeAttestation("node-1", "aws-iid", 1)
        self.node_b = NodeAttestation("node-2", "aws-iid", 1)
        self.selectors = SelectorSet.of(("k8s", "ns:default"), ("app", "billing"))
        self.agent_a = self.env.add_agent("pod-a", "node-1")
        self.agent_b = self.env.add_agent("pod-b", "node-2")
        self.agent_a.attest_and_register(self.node_a, self.selectors, spiffe("/ws/a"))
        self.agent_b.attest_and_register(self.node_b, self.selectors, spiffe("/ws/b"))

    def test_healthy_handshake_succeeds(self) -> None:
        presented = self.agent_a.begin_handshake()
        self.assertIsNotNone(presented)
        result = self.agent_b.accept_handshake(presented, expected_spiffe_id=spiffe("/ws/a"))
        self.assertEqual(result, HandshakeResult.OK)

    def test_old_svid_rejected_after_selector_change(self) -> None:
        old_presented = self.agent_a.begin_handshake()
        new_selectors = SelectorSet.of(("k8s", "ns:restricted"), ("app", "billing"))
        self.agent_a.rotate(self.node_a, new_selectors, spiffe("/ws/a"))
        # The cached old presentation must fail even though its crypto chain
        # once validated: generation fencing plus serial revocation.
        result = self.agent_b.accept_handshake(old_presented)
        self.assertIn(
            result,
            (HandshakeResult.STALE_GENERATION, HandshakeResult.REVOKED_SERIAL),
        )
        # A failed handshake must never produce a session on the peer.
        before = self.agent_b.active_session_count()
        self.assertIsNone(self.agent_b.open_session("pod-a", old_presented))
        self.assertEqual(self.agent_b.active_session_count(), before)
        # And the freshly issued SVID works.
        self.assertEqual(
            self.agent_b.accept_handshake(
                self.agent_a.begin_handshake(), expected_spiffe_id=spiffe("/ws/a")
            ),
            HandshakeResult.OK,
        )

    def test_revoked_identity_cannot_open_new_connections(self) -> None:
        self.agent_a.revoke()
        self.assertIsNone(self.agent_a.begin_handshake())
        self.assertIsNone(self.agent_a.issue_jwt(("api",)))

    def test_bundle_version_mismatch_blocks_half_open_cross_node_connection(self) -> None:
        # Move only node-1 to a new bundle; node-2 stays behind on purpose.
        self.env.x509_authority.rotate_root(new_trust_root("v2"))
        self.env.trust_store.promote_node_to_active("node-1")
        self.agent_a.rotate(self.node_a, self.selectors, spiffe("/ws/a"))
        presented = self.agent_a.begin_handshake()
        result = self.agent_b.accept_handshake(presented)
        self.assertEqual(result, HandshakeResult.BUNDLE_VERSION_MISMATCH)
        # Reverse direction is likewise blocked: no asymmetric success.
        presented_b = self.agent_b.begin_handshake()
        self.assertEqual(
            self.agent_a.accept_handshake(presented_b),
            HandshakeResult.BUNDLE_VERSION_MISMATCH,
        )

    def test_pods_sharing_spiffe_id_have_distinct_keys_and_sessions(self) -> None:
        shared = spiffe("/shared")
        agent_c = self.env.add_agent("pod-c", "node-1")
        self.agent_a.attest_and_register(self.node_a, self.selectors, shared)
        agent_c.attest_and_register(self.node_a, self.selectors, shared)
        self.assertNotEqual(
            self.agent_a.private_key_fingerprint,
            agent_c.private_key_fingerprint,
        )
        presented_c = agent_c.begin_handshake()
        session = self.agent_a.open_session("pod-c", presented_c)
        self.assertIsNotNone(session)
        self.assertEqual(self.agent_a.active_session_count(), 1)
        self.assertEqual(agent_c.active_session_count(), 0)

    def test_tampered_certificate_signature_is_rejected_cryptographically(self) -> None:
        from dataclasses import replace

        presented = self.agent_a.begin_handshake()
        self.assertIsNotNone(presented)
        # Re-encode an identical-looking certificate but corrupt the signature
        # by rebuilding through a second issuer; simplest robust tamper is to
        # flip a byte via a freshly signed unrelated certificate presented as
        # the same identity, which must fail either signature or chain checks.
        other_env = RotationEnvironment()
        rogue = other_env.add_agent("rogue", "node-1")
        rogue.attest_and_register(self.node_a, self.selectors, spiffe("/ws/a"))
        rogue_presented = rogue.begin_handshake()
        result = self.agent_b.accept_handshake(
            replace(
                rogue_presented,
                bundle_version=presented.bundle_version,
                identity=presented.identity,
                pod_id="pod-a",
            )
        )
        self.assertIn(
            result,
            (
                HandshakeResult.UNTRUSTED_CHAIN,
                HandshakeResult.SIGNATURE_INVALID,
                HandshakeResult.REVOKED_SERIAL,
            ),
        )


class JWTCachingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.env = RotationEnvironment()
        self.node = NodeAttestation("node-1", "aws-iid", 1)
        self.selectors = SelectorSet.of(("app", "billing"))
        self.agent = self.env.add_agent("pod-a", "node-1")
        self.agent.attest_and_register(self.node, self.selectors, spiffe("/ws/a"))

    def test_jwt_round_trip_and_audience_revocation_purges_cache(self) -> None:
        token = self.agent.issue_jwt(("api", "billing"))
        self.assertEqual(
            self.agent.verify_jwt(token, "api"), JWTRejection.OK
        )
        self.assertEqual(self.env.jwt_validator.cache_size, 1)
        self.env.jwt_validator.revoke_audience("api")
        self.assertEqual(self.env.jwt_validator.cache_size, 0)
        self.assertEqual(
            self.agent.verify_jwt(token, "api"),
            JWTRejection.AUDIENCE_REVOKED,
        )

    def test_stale_generation_jwt_is_rejected(self) -> None:
        token = self.agent.issue_jwt(("api",))
        self.assertEqual(self.agent.verify_jwt(token, "api"), JWTRejection.OK)
        self.agent.rotate(self.node, self.selectors, spiffe("/ws/a"))
        result = self.agent.verify_jwt(token, "api")
        self.assertIn(
            result,
            (JWTRejection.STALE_GENERATION, JWTRejection.IDENTITY_REVOKED),
        )
        fresh = self.agent.issue_jwt(("api",))
        self.assertEqual(self.agent.verify_jwt(fresh, "api"), JWTRejection.OK)

    def test_wrong_audience_and_expiry(self) -> None:
        token = self.agent.issue_jwt(("api",), ttl_seconds=60)
        self.assertEqual(
            self.agent.verify_jwt(token, "other"), JWTRejection.AUDIENCE_MISMATCH
        )
        self.assertEqual(
            self.agent.verify_jwt(token, "api", now=10**10),
            JWTRejection.EXPIRED,
        )

    def test_jwt_cache_has_hard_capacity(self) -> None:
        env = RotationEnvironment(jwt_cache_capacity=4)
        agent = env.add_agent("pod-z", "node-9")
        agent.attest_and_register(
            NodeAttestation("node-9", "aws-iid", 1),
            SelectorSet.of(("app", "z")),
            spiffe("/ws/z"),
        )
        for _ in range(10):
            token = agent.issue_jwt(("api",))
            self.assertEqual(agent.verify_jwt(token, "api"), JWTRejection.OK)
        self.assertLessEqual(env.jwt_validator.cache_size, 4)


if __name__ == "__main__":
    unittest.main()
