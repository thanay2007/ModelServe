# Implementation and verification plan

1. Establish an offline-capable CPU path with pinned packages, persistent artifacts, schema checks and a real ONNX prediction.
2. Prove batching, overload and deadline behavior with deterministic tests and concurrent calls.
3. Profile the same runtime, split by run and evaluate latency models before allowing the scheduler to use predictions.
4. Compare policies on identical request traces and preserve raw observations.
5. Connect the console to live events, validate primary workflows and check narrow screens.
6. Verify deployment configuration, document limits and record evidence here.

## Verification record · 13 December 2026

- [x] Branch `thanay` created from the empty repository. No remote publication.
- [x] Local CPU inference on Windows using Python 3.12, ONNX Runtime 1.23.2 and SQLite. Checked Alembic upgrade.
- [x] Six compact artifacts trained and exercised. Digit CNN, digit MLP, dynamically quantized INT8 MLP, Iris, synthetic regression and toy sentiment.
- [x] Optional ResNet-18, MobileNetV3 Small and DistilBERT SST-2 exported and checked with `python -m scripts.check_extras`. Both vision graphs emitted 1,000 scores on a shape probe. A two-input padded text batch returned the expected polarity labels. Large artifacts stay local.
- [x] 28 Python tests passed, including joint placement, GPU slot contention, zero Poisson arrivals, scoped keys, interrupted profiling, registration, rollback, cancellation, overload, numerical comparisons, public restrictions and training. Starlette's test client reports an AnyIO deprecation warning.
- [x] Ruff and mypy passed. Next.js 16.5.1 production build and TypeScript checks passed. npm reported zero known vulnerabilities at install time.
- [x] Three Playwright workflows passed in Chrome. Verified the exact live counter change, prediction, theme switching, API key creation and revocation, model registration and deletion, benchmark completion, comparison plots and 390 px page widths.
- [x] CPU Compose images built locally. PostgreSQL, Redis, API and web health checks passed. Tested a separate stack on ports 3100 and 8100.
- [x] Trained and evaluated the latency estimator on 5,760 observations. Saved raw data for 7,200 burst requests, 2,000 mixed-budget requests and 3,200 overload requests.
- [x] Validated CPU, GPU, production and observability Compose configurations. Ran the CPU and monitoring services locally. Verified Prometheus target health, Grafana database health, Jaeger spans and Caddy HTTPS with its local CA. Demo prediction succeeded and benchmark administration returned 403.
- [x] The Python client registered a model in Docker, warmed it, issued a prediction-only key and received setosa. The same endpoint served versions 1, 2 and 1 after rollback. Deletion revoked the key.
- [x] Verified native Windows GPU inference. ONNX Runtime recorded Gemm and Relu on CUDA for Iris. The API returned setosa with CUDA and forced CPU. Recorded 1,440 device placement arrivals and 33,552 CPU study arrivals. See [results](research.md#additional-cpu-experiments).
- [x] Ran two 15-second Locust HTTP checks. The first recorded four timeouts in 1,639 calls. The repeat recorded 2,018 calls with zero failures.
- [ ] Public hosting, remote CI and the NVIDIA container remain unverified.
- [ ] Optional multi-host scheduling, S3 artifacts, autoscaling and a full cross-hardware ablation study are outside this single-host implementation.

## Scope notes

The registry persists events for uploads, validation, registration, readiness, activation, deactivation, explicit warming, profiling, failures and deletion. The API restarts pending lab jobs from the beginning. Local worker slots share a session pool. Automatic placement can choose between verified providers. The latency predictor uses a compact static feature set plus runtime feedback and exact hardware gating. The optional observability profile includes Jaeger.

## Decisions

Use one scheduler per process so admission, resident sessions and in-flight work have a single owner. Keep the core independent of HTTP. Use SQLite locally and PostgreSQL with Redis in Compose. Ship compact trained artifacts for an offline first launch. Separate experimental measurements from current traffic. Group worker information with scheduling, version history with models and traces with monitoring.
