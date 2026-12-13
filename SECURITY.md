# Security boundary

Local mode assumes an isolated development machine and treats unauthenticated callers as administrators. Bind only to loopback. Public instances must run the restricted demo configuration with fresh storage. Private instances require bearer authentication. Never publish a local-mode instance or a development tunnel to one.

- Argon2 hashes passwords. Session tokens and API keys use cryptographic random bytes. SHA-256 digests are stored server-side. Keys can be revoked. Browser sessions use session storage, so protect the console from script injection and use HTTPS.
- Public visitors can send limited curated predictions. They cannot register models, launch unrestricted experiments, change policies or create keys. Use independent deployments to isolate customers. Aggregate metrics and scheduling metadata are shared across the instance.
- Uploaded ONNX graphs are accepted only from trusted administrators. Validation includes graph checks, an operator allowlist, shape checks, test execution and checksums. Uploaded execution uses separate processes, timeouts and sampled RSS checks, plus an address-space limit on Linux. These workers share the service account and filesystem. They are **not a hardened sandbox for hostile uploads**. Do not enable uploads for strangers. See [ONNX Runtime security guidance](https://onnxruntime.ai/docs/reference/security.html).
- There is no Python or pickle upload path. Only curated export scripts fetch third-party weights. Review weight provenance and licenses before deployment.
- Inputs and predictions are excluded from default trace records. Request identifiers, version names, statuses and timings are retained in memory. Configure `TRACE_LIMIT` to bound records. The console samples 15 minutes of metrics. Benchmark results and uploaded artifacts persist. Set an operational retention and backup policy.
- Deleting a model removes registry access immediately. Its file is unlinked at graceful shutdown to protect in-flight calls. Unlinking is not secure erasure. Use encrypted storage and review orphaned artifacts after crashes.
- PostgreSQL, Redis, Prometheus and Grafana should remain private. Use secret injection and an HTTPS edge. Rate limiting, a bounded queue and request body checks supplement external network and container limits.

Report issues privately to the repository owner with a minimal reproduction. Never include real credentials, personal inputs or proprietary models in a public issue.
