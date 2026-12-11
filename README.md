# spiffe-svid-rotation-validator

Validator and simulation for coupled SPIFFE workload-identity rotation. It
models the simultaneous update of node attestation, trust bundle, X.509-SVID
and JWT-SVID, and enforces that every workload only uses credentials matching
its current node attestation, selectors, SPIFFE ID and identity generation.

## Guarantees

* **Four-way identity consistency.** Each SVID is bound to the current node
  attestation, selector digest, SPIFFE ID in the URI SAN and identity/trust
  generation. Certificates are real P-256 X.509 objects; the validator checks
  validity, signature, SAN, pod extension, node binding, selector digest,
  generation, serial revocation and current registry state.
* **Generation-fenced rotation.** Selector/node/SPIFFE-ID changes register a new
  generation before the old record is replaced. Old X.509 serials are removed
  from the live-serial index and recorded as bounded revocation tombstones; old
  certificates fail new handshakes, and old RS256 JWT-SVIDs are rejected by
  generation fencing.
* **No cache resurrection.** JWT decisions are cached in a bounded LRU keyed by
  `(jti, sorted audiences, generation, expected audience)`. Audience revocation
  and generation supersession invalidate matching entries immediately; revoked
  audiences are tracked in a bounded set.
* **One cluster-wide trust result.** Trust bundles carry HMAC-signed manifests
  and strictly monotonic versions, including rollbacks. The coordinator converges
  every known node, not only nodes hosting affected pods. A node activates a
  bundle only after verification; handshakes pin the exact bundle version
  encoded in the certificate. Rollback republishes old root contents at a new
  higher version, so old roots/versions cannot become authoritative again and
  mixed-version half-successful connections are rejected in both directions.
* **Pod isolation for equal SPIFFE IDs.** Each `WorkloadAgent` generates its own
  P-256 key and owns its session table. Two pods may share one SPIFFE ID but
  never share key material, serial ownership or sessions.
* **Revocation fails closed.** A revoked or superseded agent cannot produce a
  presentation, open a session or mint a JWT. Failed handshakes never create a
  session; rotation closes sessions built on the previous generation.
* **Hard memory ceilings.** Identity records, revoked serial tombstones, live
  X.509 serials, JWT cache entries, revoked audiences, trust node views, bundle
  history, wait-board entries, per-agent sessions and latency samples are all
  backed by bounded containers with configurable capacities. LRU structures
  evict; non-evicting wait/set structures reject overflow explicitly.
* **Operational SLOs.** The coordinator deadline is 3 seconds. The acceptance
  benchmark measures baseline/rotation connection throughput and P99 latency
  and asserts throughput ratio `>= 0.80`, P99 ratio `<= 1.10`, convergence
  `<= 3s`, full connection success and every memory ceiling.
* **Unaffected workloads continue.** Workloads outside the affected set keep
  their identity generation but receive a re-signed SVID for the new
  cluster-wide bundle and can continue cross-node sessions.

## Requirement mapping

| Problem requirement | Enforcement |
| --- | --- |
| Old certificate passes after selector change | New generation, old serial revocation, certificate extension and registry checks |
| Another Pod inherits the same SPIFFE ID | Separate pod records, keys, serial namespaces and session tables |
| Cached JWT audience remains accepted | Composite cache key plus immediate audience/generation invalidation |
| Rollback leaves some nodes on old roots | Monotonic rollback version, signed manifest verification and cluster-wide convergence |
| Half-successful cross-node mTLS | Exact certificate bundle-version pinning checked by both peers |
| Revoked identity creates connections/JWTs | `WorkloadAgent` fail-closed gates and validator/issuer state checks |
| 3-second convergence | Deterministic coordinator deadline/polling plus fast EC certificates |
| Throughput/P99 SLO | `MetricsCollector` and `python -m svid_rotation` benchmark report |
| Bounded SVID/trust/identity/wait memory | Bounded LRU/set/ring containers and capacity snapshots in the report |
| Unaffected workloads keep communicating | Non-affected agents are re-signed onto the same target bundle |

## Layout

* `svid_rotation/bounded.py` — bounded LRU, set and one-shot wait registry.
* `svid_rotation/identities.py` — node attestation, selectors, identity
  generations, selector/node digests and bounded identity/serial registries.
* `svid_rotation/trust.py` — signed trust roots/bundles, monotonic versions,
  per-node verification and rollback semantics.
* `svid_rotation/x509.py` — real X.509-SVID issuance (`cryptography`) and the
  P-256 certificate/CA issuance, validity/binding checks and mTLS validation.
* `svid_rotation/jwt.py` — real RS256 JWT-SVID authority and fence-aware
  bounded verification cache with audience revocation.
* `svid_rotation/workload.py` — per-pod agent: private key, SVID, sessions and
  the fail-closed connection/JWT gates.
* `svid_rotation/coordinator.py` — two-phase rotation orchestration, wait board,
  convergence predicate and signed rollback.
* `svid_rotation/metrics.py` — bounded latency ring buffer and SLO evaluation.
* `svid_rotation/factory.py` — wiring helper for a complete environment.
* `svid_rotation/acceptance.py` — end-to-end scenario, benchmark and JSON
  acceptance report; `svid_rotation/__main__.py` exposes `python -m`.

## Running the tests

The suite uses only the standard library `unittest` plus the preinstalled
`cryptography` package:

```bash
python3 -m unittest discover -s tests -v
```

Or use the wrapper:

```bash
./run_tests.sh
```

## Acceptance benchmark

Run the complete security scenario and SLO/memory measurement:

```bash
python3 -m svid_rotation --agents 8 --affected 4 --requests 640 \
  --output artifacts/acceptance-report.json
```

The command prints a JSON report and exits non-zero if any measured acceptance
check fails. On this container, repeated default runs converged in roughly
`3-4 ms` with throughput ratio `0.95-1.13` and P99 ratio `0.71-0.93`; all
connection/security checks passed and every memory entry stayed below its
configured limit. A 64-Pod/32-affected stress run with 1,200 connections per phase
converged in about `13 ms` with throughput ratio `0.923` and P99 ratio `0.985`.

## Quick example

```python
from svid_rotation import (
    RotationEnvironment, RotationPlan, NodeAttestation,
    SelectorSet, SpiffeID, new_trust_root,
)

env = RotationEnvironment()
agent = env.add_agent("pod-a", "node-1")
agent.attest_and_register(
    NodeAttestation("node-1", "aws-iid", 1),
    SelectorSet.of(("app", "billing")),
    SpiffeID("example.test", "/ws/a"),
)

plan = RotationPlan(
    affected_pods=frozenset({"pod-a"}),
    new_root=new_trust_root("root-v2"),
    new_node_by_pod={"pod-a": NodeAttestation("node-1", "aws-iid", 2)},
    new_selectors_by_pod={"pod-a": SelectorSet.of(("app", "billing"), ("gen", "2"))},
    new_spiffe_id_by_pod={"pod-a": SpiffeID("example.test", "/ws/a")},
)
report = env.build_coordinator().rotate(plan)
assert report.converged and report.elapsed_seconds <= 3.0
```
