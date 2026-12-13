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
- [x] 23 Python tests passed, including registration, rollback, cancellation, overload, error recovery, numerical comparisons, public mode restrictions, rate limiting, training and profile persistence. Starlette's test client reports an AnyIO deprecation warning.
- [x] Ruff and mypy passed. Next.js 16.5.1 production build and TypeScript checks passed. npm reported zero known vulnerabilities at install time.
- [x] Three Playwright workflows passed in Chrome. Verified the exact live counter change, prediction, theme switching, API key creation and revocation, model registration and deletion, benchmark completion, comparison plots and 390 px page widths.
- [x] CPU Compose images built locally. PostgreSQL, Redis, API and web health checks passed. Tested a separate stack on ports 3100 and 8100.
- [x] Trained and evaluated the latency estimator on 5,760 observations. Saved raw data for 7,200 burst requests, 2,000 mixed-budget requests and 3,200 overload requests.
- [x] Validated CPU, GPU, production and observability Compose configurations. Only the CPU application stack was run.
- [ ] NVIDIA execution and performance comparison remain unverified. Detecting the laptop GPU is not evidence that ONNX kernels ran on it.
- [ ] Hosted HTTPS deployment, remote CI, external monitoring services and Locust HTTP saturation runs have not been exercised. No external service was provisioned.
- [ ] Optional multi-host scheduling, S3 artifacts, autoscaling and a full cross-hardware ablation study are outside this single-host implementation.

## Scope notes

The API exposes active and inactive versions. Validation, warm-up and profiling are operations, with failures reported to the client. There is no persisted transition history for every intermediate lifecycle state. The administrative jobs run within the API service and are not resumable after a process crash. Worker slots share a provider configuration. The latency predictor uses a compact static feature set plus runtime feedback and exact hardware gating. The console shows aggregate timing and retained stage durations. There is no separately hosted trace viewer.

## Decisions

Use one scheduler per process so admission, resident sessions and in-flight work have a single owner. Keep the core independent of HTTP. Use SQLite locally and PostgreSQL with Redis in Compose. Ship compact trained artifacts for an offline first launch. Separate experimental measurements from current traffic. Group worker information with scheduling, version history with models and traces with monitoring.
