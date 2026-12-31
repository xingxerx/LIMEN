# Changelog

All notable changes to LIMEN are documented in this file. Format loosely
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

- Changed: on Python 3.11 and newer the `ibm` and `all` extras accept
  qiskit 2.5 and newer (below 3), and need qiskit-aer 0.18.4 or newer. Python 3.10 keeps the
  old limits, because qiskit-aer 0.18.4 does not support it.

## [0.10.0] - 2026-12-08

- Changed: signed certificates and self-signed run receipts are free. The
  `signed_certificates` feature is now in every tier, so license keys issued
  before keep working. Receipts carry `"attestation": "self-signed, not
  witnessed"` (a label, not signed) and `limen verify` prints a `witness` line.
- Added: LIMEN Notary countersignatures (`limen.notary`, format
  `limen-notary/1`). An ML-DSA-65 signature with the LIMEN Notary key over a
  receipt's payload hash, chain head, signature, signer key and time;
  `limen verify` checks it offline against the keys in
  `limen/_notary_keys.py`, and a bad one makes the result INVALID. Guide:
  `docs/WITNESS.md`. Receipts from 0.9.3 verify unchanged.
- Docs: signed run receipts are documented. New guide `docs/RECEIPTS.md`
  (install, signing, checking, what a receipt proves and what it does not,
  file format, Python API, current limits), a receipts section in the README,
  and the tier tables in the README and `docs/LICENSING.md` list receipt
  signing and checking under Free.
- Added: `run_signed` and `verify_receipt` can be imported from the top-level
  package (`from limen import run_signed`). On 0.9.3 use
  `from limen.receipt import run_signed`.

## [0.9.3] - 2026-11-27

- Added: signed run receipts (`limen.receipt`). A receipt is one JSON file
  (format `limen-receipt/1`) holding the certificate payload, its SHA-256,
  the ledger chain head it was recorded under, an ML-DSA-65 signature over
  `{payload_sha256, chain_sha256}` and the signer's public key. Anyone can
  check it offline. Signing needs the `signed_certificates` feature (Pro or
  Team). Checking is free.
- Added: `run_signed(request, results_dir=...)`, which is `run_route_request`
  plus a receipt written to `<results_dir>/receipts/`. The signing key comes
  from the `signing_key=` argument, then `LIMEN_SIGNING_KEY`, then
  `<results_dir>/limen_signing.key`. With no key or no license the run still
  completes, no receipt is written, and the certificate's notes say why.
- Added: `SigningRouterMemory`, a `RouterMemory` that signs each certificate
  it appends and writes the receipt. It is passed to `run_route_request` as
  `memory=`, so `limen.pipeline` is unchanged.
- Added: a `limen` command. `limen keygen <dir>` creates a signing keypair
  and refuses to overwrite an existing one. `limen verify <receipt>` checks a
  receipt, with `--pubkey` to pin the signer and `--ledger` to cross-check
  the signer's ledger. Exit codes: 0 valid, 1 invalid, 2 unreadable input.
  Both commands need `pip install "limen-compiler[pqc]"`.
- Added: `verify_receipt` and `check_against_ledger` for checking receipts
  from Python. `verify_receipt` never raises and lists problems in `reasons`.
- Added: Lean-checked proof work for the `cancel_adjacent` pass.
- Tests: 12 new tests in `tests/test_receipt.py` (roundtrip, edited payload,
  edited chain head, wrong pinned key, garbage input, free tier stays
  unsigned, ledger cross-check, `run_signed` with and without a key, CLI,
  keygen).
- Note: a receipt checked without `--pubkey` only shows the file is unchanged
  since someone signed it. Pin the signer's public key when it matters who
  signed.

## [0.9.2] - 2026-11-18

- Docs: the README is rewritten for first-time users and now leads with a
  quickstart that runs with no extras. No code changes from 0.9.1.
- Changed: package status is now Alpha (was Pre-Alpha).
- Fixed: CI installs the Python dev headers so `cargo test` links on Linux.

## [0.9.1] and earlier

- Added: licensing (`limen.licensing`). Offline, ML-DSA-65 signed license
  keys with Free, Pro and Team tiers; nothing phones home. `signed_certificates`
  (signed ledger entries) needs Pro or Team, `peer_mesh` (multi-node peer
  registration) needs Team. Unsigned certificates and router memory stay free.
  `priority_routing` is reserved and not sold yet. See `docs/LICENSING.md`.
- Changed: issuer public key rotated.
- Fixed: seven tests never ran on any machine. Three files guarded on
  `importorskip("limen_core")` instead of `limen.limen_core`, and two qiskit
  tests in `test_quantum_channel.py` were hardcoded `skipif(True)`. All now run
  and pass.
- Security: the distributed coordination server no longer defaults to
  `0.0.0.0`. `LIMEN_NODE_HOST` now defaults to this machine's Tailscale
  address (so tailnet peers can reach the node), or loopback if it has none.
  Any non-loopback address, Tailscale included, needs `LIMEN_TLS_CERT` and
  `LIMEN_TLS_KEY` (and `LIMEN_TLS_CA` for mutual TLS); without them the server
  refuses to start. WireGuard encrypts a tailnet link but does not authenticate
  callers to the node. Set `LIMEN_NODE_HOST=127.0.0.1` for a local-only node, or
  accept the risk explicitly with `LIMEN_ALLOW_INSECURE_NETWORK=1` (logged
  warning). Nodes that relied on the old wildcard default must set TLS.
- Security: `scripts/deploy_node.sh` runs the node as the SSH user (it refuses
  root) inside a systemd sandbox, defaults to TLS (`--insecure` opts out,
  `--bind ADDR` picks the interface), and generates an EC certificate with a
  subject alternative name and mode 0600 key.
- Security: `scripts/limend.service` runs limend as a dedicated unprivileged
  user in a sandbox (no capabilities, read-only system, writable paths limited
  to spool, results and policy_proposals, restricted address families).
  `systemd-analyze security` exposure dropped from 9.4 UNSAFE to 3.1 OK.
- Security: `scripts/apply_proposal.py` only applies a verdict file that the
  append-only proposal ledger recorded byte-for-byte, as its latest row for
  that id and as an acceptance.
- CI: workflow actions are pinned to commit SHAs, workflow tokens are
  read-only by default, checkouts do not persist credentials, the Rust
  toolchain input is explicit, `pytest` comes from a pinned
  `requirements-ci.txt`, and Dependabot watches Actions, Cargo and pip.
- Added: self-improvement loop hardening (harness-roadmap/03). The
  proposal gate now also replays a held-out scenario set
  (`HELDOUT_SCENARIOS`, never read by the proposer) and rejects a proposal
  if any single scenario costs more than under the live policy, so a saving
  on one scenario can no longer hide an increase on another. A whole
  evaluation uses one clock reading, so a no-op proposal now reports an
  exposure delta of exactly 0. `Verdict` gained `from_dict` and optional
  held-out fields; older verdict files still load.
- Added: post-land rollback guard in limend (`--proposals-dir` or
  `LIMEN_PROPOSALS_DIR`, off when neither is set). It anchors a 20-certificate
  window in the live ledger the first time an accepted proposal is seen
  live, then confirms it or restores the prior constant and witnesses the
  result in the append-only proposal ledger. A recorded rollback is
  re-applied after a restart. It only ever acts on the proposal whose value
  is live now, and never raises into the routing loop. The rollback is
  in-process, so it also files a `-revert-` claim in
  `policy_proposals/pending/`; once CI accepts it,
  `python scripts/apply_proposal.py <id>` edits the constant in
  `budget_router.py` (accepted verdicts only, gated policies only, refuses a
  stale source or a verdict with no recorded previous value) and a human
  commits it through the PR gate.
  `scripts/limend.service` now passes `--proposals-dir`.
- Added: `limen.router.proposer` and `scripts/propose.py`, which sweep a
  gated knob against the visible scenarios and write a plain-English claim
  to `policy_proposals/pending/` for the CI verdict to judge. For
  `CRITICALITY_SPREAD_THRESHOLD` it reports a fixed point (nothing to
  propose): the meet gate forbids every move that could lower exposure and
  cost is equal in both tiers. CI runs it as an informational step.
- Fixed: `tests/test_router_proposal.py` left the live
  `CRITICALITY_SPREAD_THRESHOLD` at 50.0 for later tests.

- Fixed: the ledger-accepted routing policy
  `2026-07-24-raise-criticality-threshold` is now actually applied —
  `CRITICALITY_SPREAD_THRESHOLD` moves 2.0 -> 8.0 (`budget_router.py`).
  The proposal was accepted and witnessed in the append-only proposal
  ledger on 2026-07-24 (cost delta 0, physical-error exposure delta
  -698.7 across the replay scenarios) but never merged into the source,
  so QUBOs with moderately skewed criticality spectra (spread in
  [2.0, 8.0)) kept being routed into Tier 2 (HW_CERTIFIED) and paying
  for surface-code ECC allocation with no measured benefit. Tests and
  examples whose Tier-2 fixtures relied on the old cutoff now use
  genuinely heavy-tailed spectra (16-leaf star Max-Cut, spread 8.5), or
  pin `force_tier=Tier.HW_CERTIFIED` where Tier 2 is the thing under
  test (`examples/router_tier2_kingston.py` and its fetch companion).
- Fixed: `scripts/qpu_smoke_tier2.py` pointed its `results_dir` at
  `scripts/results/` instead of the repo-root `results/`. That directory
  holds no certs or calibration snapshots, so the smoke-test run planned
  against bare `DEFAULT_FLEET` priors — which is how its persisted plan
  (`scripts/results/router_tier2_kingston_d9a0...state.json`) landed on
  `ibm_fez` via the alphabetical name tiebreak with the hardcoded 1e-3
  physical_error_rate despite three calibrated backends being available.
  Pointing at `results/` folds real history/calibration into the fleet
  and restores the re-attach contract with
  `examples/router_tier2_kingston_fetch.py`, which reads the repo-root
  results dir.
- ECC everywhere it applies: the surface-code logical-error certificate
  now covers every hardware tier, every certificate shape, and every
  downstream consumer. (1) `route()` sets `encode_logical=True`,
  `distance`, calibration-derived `physical_error_rate` and the
  `measured_logical_error` prior for Tier 1 (`HW_STANDARD`) plans as well
  as Tier 2 -- the term is an analytic, solution-agnostic model that
  costs no credits and no qubits, so there was no reason a noisy Tier 1
  run should report no logical error rate (and feed nothing into the
  router ledger). The criticality-ranked patch budget
  (`patch_assignments`/`physical_qubit_budget`) stays Tier 2 only; Tier 0
  plans now carry an explicit "ECC: skipped (noiseless)" note.
  (2) `run_pipeline` and `run_cut_route_request` compute the term through
  one shared helper (`limen.pipeline._certify_ecc`), and
  `CuttingCertificate` gained `aggregate_logical_error_rate`,
  `predicted_logical_error_bound`, `measured_logical_error_prior` and
  `roundtrip_corrects_all_weight1` -- previously a cut-circuit run only
  reported the per-qubit rate with no n-qubit aggregate, no prior bound
  and no gate-executed round-trip. (3) `_record_route_outcome` and
  `build_route_report` accept a `CuttingCertificate`: before, both
  raised `AttributeError` on it and were silently swallowed by the
  best-effort wrappers, so cut-circuit hardware runs were never
  witnessed in the ledger nor given a route report. `RouteReport` also
  gained `ecc_distance` and `predicted_logical_error_bound` (rendered in
  the markdown next to the raw rates); `success_probability` is None for
  a cutting run. `limen.router.proposal`'s physical-error-exposure proxy
  deliberately still counts Tier 2 scenarios only -- it is a
  policy-evaluation metric, not an ECC application.
- Persistent router memory (`limen.router.memory`): a SQLite ledger
  (`RouterMemory`) that makes the budget router stateful across runs.
  Three parts: (1) a backend sample ledger with trend-aware stats —
  recency-weighted (exponential half-life) estimates plus a
  least-squares drift slope, folded into a fleet by `apply_memory()`
  under the conservative-envelope rule (a rising/worsening trend bumps
  the estimate up to its projection at now; an improving trend is never
  extrapolated); (2) a content-addressed transpile cache
  (`transpile_cache_key`/`_get`/`_put`, LRU-evicted, payloads are opaque
  bytes — no qiskit dependency); (3) an append-only certificate ledger:
  each entry hash-chained to its predecessor, UPDATE/DELETE blocked by
  SQL triggers, the whole chain re-verifiable via `verify_ledger()`, and
  optionally ML-DSA-65-signed over the chain head (binding each
  signature to the entire prior history — `limen.security.pqc`, opt-in
  as ever). `ingest_results()` backfills the sample ledger from existing
  `results/` certs and calibration snapshots incrementally
  (mtime-deduplicated), and `informed_fleet()` gained an optional
  `memory=` argument that applies the ledger's estimates last, after the
  flat history/calibration scans.
- Router/pipeline hot-path cleanup: `informed_fleet()` no longer runs the
  legacy flat `scan_results`/`scan_calibration` rescan when a `memory=`
  ledger is supplied (that rescan is a strict subset of what
  `RouterMemory.ingest_results` already covers, so it was pure redundant
  I/O once the ledger is warm — ~45% of the call's cost on a 500-cert
  results_dir in local profiling). `run_route_request()`'s
  `memory=True`/path shapes now close the sqlite3 connection they open
  before returning instead of leaving it for GC; pass a long-lived
  `RouterMemory` instance for high-frequency looped calls to avoid the
  ~1ms/call reconnect cost entirely.
- `RouterMemory.archive_and_compact()`: the retention policy for the
  certificate ledger, closing the gap flagged above. Moves all but the
  most recent N entries into an on-disk JSONL archive file and replaces
  them in the live table with one checkpoint row, so the hot table stops
  growing without bound while nothing is actually lost — the archived
  entries are recoverable verbatim, and `verify_ledger(deep=True)` walks
  through checkpoints into their archive files to re-verify the full
  chain back to genesis (default `verify_ledger()` trusts a checkpoint's
  claimed chain value without re-reading its archive, the same
  trust-the-checkpoint posture as a pruned blockchain node). The live
  table's UPDATE/DELETE triggers stay enforced for ordinary use; this
  method is the one deliberate, audited exception, and it always
  replaces what it removes with a verifiable pointer. Not run
  automatically — callers with production-scale traffic should schedule
  it periodically.
- Built and installed the `limen_core` Rust extension (`maturin develop
  --release`) in the dev environment used for this work. Fixes the 3
  tests that were failing on `ImportError: cannot import name
  'limen_core'` (cutting reconstruction, decode/energy brute force) and
  gives `limen.gates.simulator.probabilities` its ~10x-faster Rust
  statevector path instead of the pure-Python fallback — not a code
  change, a build-environment fix; `limen_core` still needs to be built
  wherever this repo is checked out (it's not committed as a binary).

## [0.8.4] - 2026-07-21

- Guarded ML-DSA import in `limen.security.pqc`: importing the module
  without `cryptography>=48` installed now raises an `ImportError` with
  the install hint (`pip install limen-compiler[pqc]`) instead of a raw
  `ModuleNotFoundError`/`ImportError` from deep inside `cryptography`.
  `tests/test_pqc.py` skips cleanly when the dependency is absent,
  matching every other optional-extra test module.
- Read the classical register by name instead of assuming `"c"`
  (`limen.pipeline._get_counts_from_pub_result`): QPU/Aer results no
  longer fail when the circuit's classical register is named e.g.
  `"meas"`; reused from `limen/communication/channel.py` and the Tier 2
  Kingston example.
- Renamed all `pip install limen[...]` references (README, docs, error
  messages) to `pip install limen-compiler[...]` to match the published
  PyPI package name.
- Tier 2 QPU-path integration smoke test for `run_route_request()`.

## [0.8.3] - 2026-07-07

Note: the entries below sat under "Unreleased" when v0.8.3 was tagged,
but the tagged code contained all of them — they shipped in 0.8.3.

- `informed_fleet()` (`limen.router`): one call that folds run history
  (`apply_history`/`scan_results`) and calibration snapshots
  (`apply_calibration`/`scan_calibration`) into a fleet, replacing the
  hand-wired two-step chain in every caller. The
  `router_tier2_kingston(_fetch)` examples now route against it, so
  submissions and plan rebuilds use measured `physical_error_rate` and
  run-history priors instead of raw `DEFAULT_FLEET`.
- Measured logical-error prior in the certificate: `route()` forwards a
  backend's history-derived `measured_logical_error` into
  `pipeline_kwargs`; `run_pipeline()` records it as
  `EndToEndCertificate.measured_logical_error_prior` and sets
  `predicted_logical_error_bound = max(model, prior)` — a conservative
  envelope, never an average. `aggregate_logical_error_rate` stays the
  surface-code model's own prediction. The Tier 2 fetch example's
  within-prediction check now compares against the bound.
- T1/T2 decoherence term in `fetch_backend_calibration()`: the
  `physical_error_rate` proxy now averages two-qubit gate error, readout
  error, and an exponential T1-relaxation estimate scaled by
  `expected_two_qubit_depth`; snapshots also record `avg_t1`/`avg_t2`/
  `avg_two_qubit_gate_length`. Unvalidated against a measured deficit
  until the next calibrated hardware run lands.
- `run_pipeline_from_plan()` and `run_route_request()`
  (`limen.pipeline`): RoutePlan and RouteRequest execution entry points.
  `run_route_request()` is the zero-manual-steps path — QUBO + budget in,
  certified answer out: builds the informed fleet, routes, and executes;
  IBM QPU plans go through the decoupled submit -> poll -> certify chain
  with job state persisted to `results_dir` at every poll.
- Cut-circuit bridge (`limen.cutting.qubo_bridge`, `.certificate`,
  `.local_dispatch`): `RoutePlan.use_cutting` plans (problem too large for
  any single backend) now dispatch through `run_cut_route_request()`
  instead of raising `NotImplementedError`. Decomposes the QUBO into Ising
  terms, reconstructs per-qubit `<Z_i>` marginals via `limen.cutting`,
  decodes a solution bitstring by threshold rounding, and certifies it
  with the same ECC term `run_pipeline()` uses. Returns a
  `CuttingCertificate`, not `EndToEndCertificate` (`is_optimal` is always
  `None`; `reconstructed_expected_energy` is an explicitly documented
  mean-field approximation) since circuit cutting reconstructs
  expectation values, not a brute-force-verified optimal bitstring.
- gRPC peer auto-discovery: `run_route_request()` falls back to
  `NodeConfig.from_env().known_peers` (`LIMEN_KNOWN_PEERS`) when
  `server_addresses` is omitted and `LIMEN_NODE_ID` is set.
  `RoutePlan.server_addresses` now records the decision so a plan is
  self-describing for async re-execution.
- Co-design history loop (`limen.codesign.solver.codesign_from_history`):
  seeds a fresh `run_codesign()` run from the best prior chain-strength
  found in `results/` for a given backend. `CoDesignResult` gained
  `to_dict()`/`from_dict()`. Deliberately standalone rather than wired
  into `run_route_request()`'s D-Wave dispatch, since that path compiles
  against a complete hardware graph where `chain_strength` is provably
  inert.
- Substrate-aware routing (`limen.router.problem_profile`): a
  `frustration_index` heuristic and `ProblemProfile` signal, plus
  `BackendProfile.substrate_affinity`, used strictly as a tiebreaker in
  `_select_backend()` after all existing cost/capacity/validation
  filtering — regression-tested to never override those criteria.
- IBM fleet calibration extended to `ibm_fez` and `ibm_marrakesh` (in
  addition to `ibm_kingston`) via `fetch_backend_calibration()`, hardened
  against qubits with missing T1/T2 data.
- `.github/workflows/ci.yml`: cargo test + pytest (py3.11/3.12) matrix,
  building the `limen_core` extension via maturin and installing every
  optional backend extra so `importorskip`-guarded tests run instead of
  skipping.
- Stoer-Wagner min-cut graph partitioning (`limen.distributed.partition`
  + `src/graph_partition.rs`): recursive min-cut bisection replaces
  lexicographic variable chunking, keeping heavily-coupled variables in
  the same partition instead of splitting them by alphabetical name order.
- Second calibrated Tier 2 hardware run submitted on ibm_kingston (job
  `d96mijgtcv6s73djv5a0`), the first routed with a calibration-seeded
  `physical_error_rate` (2.586e-2 vs the prior run's 1e-3 guess).
- Budget router (`limen.router`): deterministic fidelity-tier planning for
  QUBO runs — picks a tier, backend, cutting strategy, ECC allocation, and
  shot count against an explicit credit budget before anything is submitted
  (`route()`, `RouteRequest`/`RoutePlan`, `DEFAULT_FLEET`).
- Router cost-model seeding from real run history
  (`limen.router.history`): `scan_results()`/`apply_history()` fold cached
  `results/*.json` run records into the fleet's backend profiles offline.
- Router calibration seeding from live hardware
  (`limen.router.calibration`): `fetch_backend_calibration()` queries
  gate/readout error from IBM Runtime; `scan_calibration()`/
  `apply_calibration()` fold cached `results/calibration_*.json` snapshots
  in offline. `route()` now prefers a backend's calibrated
  `physical_error_rate` over the request's hardcoded default — the first
  real ibm_kingston snapshot (2.586e-2) is 25x closer to measured Tier 2
  behavior than the old 1e-3 guess.
- Crash-resilient QPU job lifecycle (`limen.router.job_state` +
  `pipeline.submit_qpu_job()`): submission is decoupled from
  result-waiting; job state (SUBMITTED/QUEUED/RUNNING/DONE/ERROR/
  CANCELLED/TIMED_OUT) is persisted to disk at every step so a closed
  terminal or mid-poll crash can't strand a completed job. Includes a
  transient-error-only retry helper; errored/cancelled jobs are never
  auto-resubmitted. First hardware validation: ibm_kingston Tier 2 run,
  job `d965qgotcv6s73djc1l0`.
- Azure Quantum backend adapter for Atom Computing gate-model
  neutral-atom devices (`limen.backends.azure_atom`). Status: DORMANT —
  import-clean and unit-tested, but never exercised against a live Azure
  Quantum workspace; not in `DEFAULT_FLEET` until hardware-validated.
- Probabilistic validator refactor with a Rust-extension parity guard
  test (`tests/test_rust_exports.py`), catching stale-wheel drift between
  `limen_core` and the Python fallbacks.

## [0.8.2] - 2026-07-01

- Adaptive ECC patch-budget allocation (`limen.ecc.budget`): wires the
  Rust `qubo_criticality`/`select_patches` primitives (added in 0.8.1) into
  a Python-callable `allocate_ecc_budget()`, closing the gap where they
  were implemented and exposed but never called from any pipeline.
- Rust `limen_core` extension: moved more compute-hot loops (statevector
  simulation, circuit cutting reconstruction, QUBO solving via Qiskit
  exact/QAOA/VQE) into native code.
- Fixed analog interface dependency gaps and stale README status claims.
- Real-hardware circuit cutting (`limen_core::cutting`) and QPU
  job-fetching tools; validated TSP QAOA pipeline on real hardware.

## [0.8.1] - 2026-06-29

- QEC surface-code module: criticality-ranked patch budgeting
  (`src/ecc/selector.rs`, `src/scoring.rs::qubo_criticality`) and circuit
  remapping utilities.
- Open Quantum backend integration for cross-vendor hardware submission;
  fixed an OpenQASM2 `u`-gate bug and validated the Rigetti node.
- NYC VRP demo script with fleet/result certificates.

## [0.8.0] - 2026-06-27

- Logical-qubit layer above physical compilation: distance-3 rotated
  surface code, circuit-level round-trip, and end-to-end QUBO-to-
  certification pipeline.
- Multi-node coordination layer (`limen.distributed`) with distributed
  compilation support in `run_pipeline`.
- Neutral-atom backend: geometric embeddability checks and compilation
  certification.
- Closed-loop Stackelberg co-design for D-Wave QPUs with chain-break
  fraction feedback; chain-based minor-embedding.
- VRP frontend with depot-duplication logic and route decoding.
- Live fleet discovery tool and multi-backend TSP benchmark.

## [0.7.0] - 2026-06-25

- Quantum communication module: teleportation and BB84 QKD protocols,
  quantum channel primitives, neutral-atom backend infrastructure.
- Quantum teleportation circuit execution and fidelity estimation on
  real IBM QPUs; cross-layout fidelity benchmark on `ibm_kingston`.
- Parity-based LHZ compilation for the neutral-atom backend; documented
  universality theorems.

## [0.6.0] - 2026-06-22

- LHZ parity encoder and QuEra/IBMQ calibration loaders.
- Qiskit backend and TSP eil51 benchmark pipeline with a
  `CompilationCertificate`.
- D-Wave backend and neutral-atom delta-model support (Phase 3
  completion tests); live IBM calibration and Qiskit error mitigation.

## [0.5.0] - 2026-06-10

- Closed the co-design loop on real IBM QPU hardware; added a
  pure-Python solver fallback.
- Neutral-atom geometric embeddability check; expanded LHZ certification
  tests; `exact_ising_norm` in Rust.

## [0.4.0] - 2026-06-10

- Phase 3 analog compilation certificates and BEC backend.

## [0.3.1] - 2026-06-09

- IBM QPU demo comparing `ibm_kingston` to the local exact simulator.

## [0.3.0] - 2026-06-05

- Phase 3 foundations: analog substrates, Hamiltonian IR, stub backends,
  and exact verification.
- `HardwareDeltaModel` calibration layer with Rust delta-correction
  functions.

## [0.2.0] - 2026-06-05

- Phase 2 co-design loop: Rust/PyO3 Stackelberg solver plus Python
  co-design layer, with oscillation-penalised learning-rate stability
  tracking (kappa).
- Qiskit and D-Wave backend adapters; end-to-end Max-Cut QUBO demo.

## [0.1.0-alpha] - 2026-06-04

- Initial project scaffold: `LogicalGraph` IR, lexicographic QUBO
  compiler, PyQUBO frontend adapter, and a probabilistic QUBO validator.
