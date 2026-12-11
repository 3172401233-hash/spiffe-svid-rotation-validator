"""Executable acceptance scenario and SLO benchmark.

The unit tests encode individual guarantees. This module wires the complete
environment together and measures the operational acceptance criteria from the
task:

* coordinated rotation converges within three seconds;
* post-rotation connection throughput stays at least 80% of baseline;
* P99 connection latency grows by at most 10%;
* every named in-memory structure stays under its configured capacity;
* old credentials, shared SPIFFE IDs and revoked JWT audiences fail closed;
* unaffected workloads can still establish sessions.

Run it with ``python3 -m svid_rotation``.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass

from .coordinator import RotationPlan, RotationStatus
from .factory import RotationEnvironment, new_trust_root
from .identities import NodeAttestation, SelectorSet, SpiffeID
from .jwt import JWTRejection
from .x509 import HandshakeResult


@dataclass(frozen=True)
class ConnectionBenchmark:
    requests: int
    successful: int
    requests_per_second: float
    avg_latency_ms: float
    p99_latency_ms: float

    @property
    def success_ratio(self) -> float:
        return self.successful / self.requests if self.requests else 0.0


def percentile_ms(samples_ms: list[float], percentile: float = 99.0) -> float:
    if not samples_ms:
        return 0.0
    ordered = sorted(samples_ms)
    rank = (percentile / 100.0) * (len(ordered) - 1)
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def benchmark_connections(
    env: RotationEnvironment,
    clients: list,
    servers: list,
    requests: int,
    warmup: int = 16,
) -> ConnectionBenchmark:
    for index in range(warmup):
        client = clients[index % len(clients)]
        server = servers[(index + 1) % len(servers)]
        presented = client.begin_handshake()
        if presented is not None:
            server.open_session(client.pod_id, presented, client.identity.spiffe_id)

    latencies: list[float] = []
    successful = 0
    started = time.perf_counter()
    for index in range(requests):
        client = clients[index % len(clients)]
        server = servers[(index + 1) % len(servers)]
        started_request = time.perf_counter()
        presented = client.begin_handshake()
        session = None
        if presented is not None and client.identity is not None:
            session = server.open_session(
                client.pod_id,
                presented,
                expected_spiffe_id=client.identity.spiffe_id,
            )
        latencies.append((time.perf_counter() - started_request) * 1000.0)
        successful += session is not None
    elapsed = time.perf_counter() - started
    return ConnectionBenchmark(
        requests=requests,
        successful=successful,
        requests_per_second=requests / elapsed if elapsed > 0 else 0.0,
        avg_latency_ms=sum(latencies) / len(latencies),
        p99_latency_ms=percentile_ms(latencies),
    )


def _memory_snapshot(env: RotationEnvironment, coordinator) -> dict[str, list[int]]:
    agent_sessions = sum(agent.active_session_count() for agent in env.agents.values())
    agent_session_capacity = sum(agent.session_capacity for agent in env.agents.values())
    return {
        "identity_mappings": [len(env.registry), env.registry.capacity],
        "revoked_serial_tombstones": [
            env.registry.revoked_serial_count,
            env.registry.revoked_serial_capacity,
        ],
        "live_x509_serials": [
            env.x509_authority.live_serial_count,
            env.x509_authority.live_serial_capacity,
        ],
        "jwt_verification_cache": [
            env.jwt_validator.cache_size,
            env.jwt_validator.cache_capacity,
        ],
        "revoked_jwt_audiences": [
            env.jwt_validator.revoked_audience_size,
            env.jwt_validator.revoked_audience_capacity,
        ],
        "trust_node_views": [
            env.trust_store.node_count(),
            env.trust_store.node_capacity,
        ],
        "trust_bundle_history": [
            env.trust_store.history_count(),
            env.trust_store.history_capacity,
        ],
        "rotation_wait_records": [
            len(coordinator.wait_board),
            coordinator.wait_board.capacity,
        ],
        "agent_sessions": [agent_sessions, agent_session_capacity],
    }


def run_acceptance(
    agent_count: int = 8,
    affected_count: int = 4,
    requests_per_benchmark: int = 640,
    convergence_limit_seconds: float = 3.0,
) -> dict:
    if not 1 <= affected_count <= agent_count:
        raise ValueError("affected_count must be between 1 and agent_count")

    env = RotationEnvironment(
        registry_capacity=max(agent_count * 4, 64),
        node_capacity=max(agent_count * 4, 64),
        jwt_cache_capacity=1024,
        wait_board_capacity=max(agent_count * 4, 64),
        session_capacity=512,
        convergence_deadline=convergence_limit_seconds,
    )

    agents = []
    for index in range(agent_count):
        node_id = f"node-{index}"
        pod_id = f"pod-{index}"
        agent = env.add_agent(pod_id, node_id)
        agent.attest_and_register(
            NodeAttestation(node_id, "aws-iid", 1),
            SelectorSet.of(("app", "rotation"), ("index", str(index))),
            SpiffeID("example.test", f"/ws/{index}"),
        )
        agents.append(agent)

    old_presentations = {
        agent.pod_id: agent.begin_handshake()
        for agent in agents[:affected_count]
    }

    baseline = benchmark_connections(
        env, agents, agents, requests_per_benchmark
    )

    affected = frozenset(agent.pod_id for agent in agents[:affected_count])
    plan = RotationPlan(
        affected_pods=affected,
        new_root=new_trust_root("root-v2"),
        new_node_by_pod={
            agent.pod_id: NodeAttestation(agent.node_id, "aws-iid", 2)
            for agent in agents[:affected_count]
        },
        new_selectors_by_pod={
            agent.pod_id: SelectorSet.of(
                ("app", "rotation"), ("index", str(index)), ("tier", "v2")
            )
            for index, agent in enumerate(agents[:affected_count])
        },
        new_spiffe_id_by_pod={
            agent.pod_id: agent.identity.spiffe_id
            for agent in agents[:affected_count]
        },
    )

    coordinator = env.build_coordinator()
    rotation_started = time.perf_counter()
    report = coordinator.rotate(plan)
    rotation_wall_seconds = time.perf_counter() - rotation_started

    rotated = benchmark_connections(
        env, agents, agents, requests_per_benchmark
    )

    throughput_ratio = (
        rotated.requests_per_second / baseline.requests_per_second
        if baseline.requests_per_second > 0
        else 1.0
    )
    p99_growth_ratio = (
        rotated.p99_latency_ms / baseline.p99_latency_ms
        if baseline.p99_latency_ms > 0
        else 1.0
    )

    checks: dict[str, bool] = {}
    checks["rotation_converged"] = report.status is RotationStatus.CONVERGED
    checks["convergence_within_3s"] = (
        report.elapsed_seconds <= convergence_limit_seconds
        and rotation_wall_seconds <= convergence_limit_seconds
    )
    checks["baseline_all_connections_succeeded"] = (
        baseline.successful == baseline.requests
    )
    checks["rotated_all_connections_succeeded"] = (
        rotated.successful == rotated.requests
    )
    checks["throughput_at_least_80_percent"] = throughput_ratio >= 0.80
    checks["p99_growth_at_most_10_percent"] = p99_growth_ratio <= 1.10

    old_rejection = HandshakeResult.OK
    for old_presentation in old_presentations.values():
        if old_presentation is not None:
            old_rejection = agents[1].accept_handshake(old_presentation)
            if old_rejection is not HandshakeResult.OK:
                break
    checks["old_credentials_rejected_after_rotation"] = (
        old_rejection is not HandshakeResult.OK
    )

    shared_a = env.add_agent("shared-a", "node-shared-a")
    shared_b = env.add_agent("shared-b", "node-shared-b")
    shared_id = SpiffeID("example.test", "/shared-only")
    shared_selectors = SelectorSet.of(("app", "shared"))
    shared_node_a = NodeAttestation("node-shared-a", "aws-iid", 1)
    shared_node_b = NodeAttestation("node-shared-b", "aws-iid", 1)
    shared_a.attest_and_register(shared_node_a, shared_selectors, shared_id)
    shared_b.attest_and_register(shared_node_b, shared_selectors, shared_id)
    checks["same_spiffe_id_pods_have_distinct_keys"] = (
        shared_a.private_key_fingerprint != shared_b.private_key_fingerprint
    )
    shared_session = shared_a.open_session(
        "shared-b", shared_b.begin_handshake(), shared_id
    )
    checks["same_spiffe_id_pods_have_distinct_sessions"] = shared_session is not None

    jwt_agent = agents[0]
    jwt_token = jwt_agent.issue_jwt(("acceptance-audience",))
    jwt_before = jwt_agent.verify_jwt(jwt_token, "acceptance-audience")
    env.jwt_validator.revoke_audience("acceptance-audience")
    jwt_after = jwt_agent.verify_jwt(jwt_token, "acceptance-audience")
    checks["jwt_audience_revocation_cannot_resurrect_cache"] = (
        jwt_before is JWTRejection.OK and jwt_after is JWTRejection.AUDIENCE_REVOKED
    )

    unaffected_communication = True
    if affected_count < agent_count:
        unaffected_client = agents[affected_count]
        unaffected_presentation = unaffected_client.begin_handshake()
        unaffected_session = agents[0].open_session(
            unaffected_client.pod_id,
            unaffected_presentation,
            unaffected_client.identity.spiffe_id,
        )
        reverse_presentation = agents[0].begin_handshake()
        reverse_result = unaffected_client.accept_handshake(
            reverse_presentation, expected_spiffe_id=agents[0].identity.spiffe_id
        )
        unaffected_communication = (
            unaffected_session is not None
            and reverse_result is HandshakeResult.OK
        )
    checks["unaffected_workloads_keep_communicating"] = unaffected_communication

    memory = _memory_snapshot(env, coordinator)
    memory_within_limits = all(used <= limit for used, limit in memory.values())
    checks["all_memory_structures_have_hard_limits"] = memory_within_limits

    success = all(checks.values())
    return {
        "success": success,
        "parameters": {
            "agent_count": agent_count,
            "affected_count": affected_count,
            "requests_per_benchmark": requests_per_benchmark,
            "convergence_limit_seconds": convergence_limit_seconds,
        },
        "rotation": {
            "status": report.status.value,
            "target_bundle_version": report.target_bundle_version,
            "report_elapsed_seconds": report.elapsed_seconds,
            "wall_elapsed_seconds": rotation_wall_seconds,
            "converged_nodes": report.converged_node_ids,
            "converged_pods": report.converged_pods,
        },
        "baseline": asdict(baseline),
        "rotated": asdict(rotated),
        "slo": {
            "throughput_ratio": throughput_ratio,
            "minimum_throughput_ratio": 0.80,
            "p99_growth_ratio": p99_growth_ratio,
            "maximum_p99_growth_ratio": 1.10,
            "convergence_limit_seconds": convergence_limit_seconds,
        },
        "memory": {
            name: {"used": used, "limit": limit}
            for name, (used, limit) in memory.items()
        },
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the SPIFFE SVID rotation acceptance benchmark."
    )
    parser.add_argument("--agents", type=int, default=8)
    parser.add_argument("--affected", type=int, default=4)
    parser.add_argument("--requests", type=int, default=640)
    parser.add_argument("--deadline", type=float, default=3.0)
    parser.add_argument(
        "--output", type=str, default="", help="Optional JSON report path."
    )
    args = parser.parse_args(argv)

    report = run_acceptance(
        agent_count=args.agents,
        affected_count=args.affected,
        requests_per_benchmark=args.requests,
        convergence_limit_seconds=args.deadline,
    )
    rendered = json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True)
    print(rendered)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(rendered + "\n")
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
