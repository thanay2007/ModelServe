<div align="center">

<img src="frontend/app/icon.svg" width="62" alt="ModelServe logo">

# ModelServe

**An ONNX inference server with a deadline-aware batch scheduler and a latency prediction lab.**

![Python 3.12](https://img.shields.io/badge/Python-3.12-2759dc?style=flat-square)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-1.23.2-127969?style=flat-square)
![FastAPI](https://img.shields.io/badge/API-FastAPI-078477?style=flat-square)
![Next.js](https://img.shields.io/badge/Next.js-16-14203a?style=flat-square)
![Docker Compose](https://img.shields.io/badge/Docker-Compose-2261dc?style=flat-square)

[Quick start](#quick-start) · [Architecture](ARCHITECTURE.md) · [API](#prediction-api) · [Experiments](#measured-results) · [Deployment](docs/deployment.md) · [Research](docs/research.md)

</div>

![ModelServe homepage with interactive prediction request](docs/home.png)

## What does ModelServe do?

Suppose eight people send photos to the same classifier within a few milliseconds. Running eight separate forward passes can waste compute. Waiting for eight photos when only one person is using the service can make that person wait for no benefit.

ModelServe makes that decision at request time. It accepts individual predictions over HTTP, groups compatible inputs, checks how much time remains before the earliest deadline and dispatches a tensor batch to an available worker. Each caller receives only its own result, along with the model version, worker, batch size and measured timings.

The project also addresses a harder question. **How much execution time should the scheduler reserve before a batch even exists?** A profiling pipeline measures actual ONNX Runtime executions, trains regression models and evaluates predictions on unseen runs. The ML scheduler uses those estimates to compare feasible batch sizes. You can inspect the decision and compare it against simpler policies on the same traffic pattern.

The serving engine runs on one machine. Its queue, dispatch logic, worker pool, session cache and benchmark generator are implemented in this repository. ONNX Runtime executes the model graphs. The Next.js console is a client of the same API available to other applications.

## Quick start

With Docker Desktop or Docker Engine and Compose v2 running, open a terminal in the repository root.

```sh
docker compose up --build -d --wait
```

Open the [web console](http://localhost:3000/console) or [interactive API reference](http://localhost:8000/docs). The first build downloads dependencies. Six small trained ONNX artifacts are already included. No GPU, external inference account or model download is needed.

> [!IMPORTANT]
> Local mode grants administrator access to anyone who can reach the application. The default Compose ports are bound to loopback. Read [Security](SECURITY.md) before exposing any service.

| Try this | What to look for |
| --- | --- |
| **Playground** → select **Iris MLP** → **Run prediction** | The example flower is classified as setosa. Copy the generated API example to repeat the request. |
| **Scheduler** → **Send 16 requests** | Select a batch to compare the estimate against the actual execution time and inspect its remaining deadline slack. |
| **Models** → **Register model** | Upload [iris.onnx](models/iris.onnx) under a new ID such as `my-iris`. Set labels to `setosa,versicolor,virginica`. |
| **Benchmarks** → **Run benchmark** | Compare individual inference and batching, then export every request as CSV or JSON. |
| **Latency predictor** → **Retrain locally** | Build a matching hardware profile. Until then, a mismatched host uses fallback estimates. |

Stop the stack with `docker compose down`. Named volumes retain the database and uploaded artifacts.

<details>
<summary><strong>Run from source with Python 3.12, uv and Node.js 22</strong></summary>

Use two terminals. The native path uses SQLite and in-process rate counters unless database and Redis URLs are supplied.

```sh
uv sync --frozen --extra cpu
uv run --frozen --extra cpu alembic upgrade head
uv run --frozen --extra cpu uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

```sh
cd frontend
npm ci
npm run dev -- --hostname 127.0.0.1
```

The browser uses same-origin requests. Next.js forwards `/api/*`, `/docs` and `/openapi.json` to the backend. Set `API_ORIGIN` before building if the backend is hosted separately. See [deployment options](docs/deployment.md) for private access, HTTPS, monitoring and GPU configuration.

</details>

## How a request travels

```mermaid
flowchart LR
  A[SDK or console] --> B[FastAPI]
  B --> C[Validate and select version]
  C --> D[Bounded request queue]
  D --> E[Batch scheduler]
  E --> F[ONNX Runtime workers]
  F --> G[Split output rows]
  G --> A
  H[(Registry and artifacts)] --> C
  I[Profile and latency model] --> E
  F -. measured timings .-> J[Telemetry]
  J -. SSE .-> A
```

- **Admission** limits queue depth and per-tenant usage. Model ID, version, checksum, shape or sequence bucket, and dtype determine compatibility.
- **Scheduling** uses a monotonic clock. For each candidate it subtracts estimated load, execution and response work from the earliest remaining budget. A partial batch can leave before the wait limit.
- **Execution** reuses warm sessions in a memory-budgeted LRU cache. Blocking inference runs off the event loop. Uploaded graphs use isolated subprocesses.
- **Observability** separates queue delay, setup, execution and postprocessing. The dashboard streams real measurements. Benchmark runs have their own queues and stored reports.

![A real batch decision, its worker, measured time and remaining deadline slack](docs/scheduler.png)

[Read the architectural decisions and failure behavior →](ARCHITECTURE.md)

## Supported models

| Model | Input example | Output | Evaluation |
| --- | --- | --- | --- |
| TinyConv | Single grayscale digit | 10 digit scores | 97.78% accuracy |
| Digit MLP · FP32 / INT8 | Same 8 × 8 image | 10 digit scores | 98.06% / 98.06% |
| Iris MLP | Four flower measurements in cm | Three species | 30/30 held-out flowers |
| Sentiment Lite | Short English review | Positive or negative | Toy vocabulary demo |
| Linear regressor | Three numeric features | Scalar | 0.0160 MAE on synthetic data |

Digit scores use the same 360 held-out UCI Digits examples. Validation accuracy describes a dataset. An individual score is an uncalibrated softmax output. The sentiment demo uses word presence and cannot interpret negation. See the [training code](scripts/train.py) and [catalogue](models/catalog.json) for exact inputs and splits.

Optional [export recipes](scripts/export.py) cover ResNet-18, MobileNetV3 Small and a DistilBERT SST-2 encoder. Large weights stay out of Git. Uploaded artifacts must follow the [compatibility contract](docs/models.md). Generative language models, arbitrary checkpoints and custom operators are outside the serving contract.

## Prediction API

To publish your own model, run `uv run --frozen --extra cpu python -m sdk.examples.upload` from this directory with the API running. It registers a uniquely named copy of the Iris classifier, warms the session, creates a prediction-only key and makes a request. See the [client walkthrough](docs/api.md#publish-a-model-from-python) for the code, URL, credentials and version updates.

```sh
curl -X POST http://localhost:8000/api/v1/models/iris/predict \
  -H 'Content-Type: application/json' \
  -d '{"input":[5.1,3.5,1.4,0.2],"budget_ms":100}'
```

```python
from sdk.python.modelserve import ModelServe

client = ModelServe()
response = client.predict("iris", [5.1, 3.5, 1.4, 0.2], budget_ms=100)
print(response["prediction"]["scores"][0]["label"])
print(response["queue_ms"], response["execution_ms"], response["batch_size"])
```

Private instances require `Authorization: Bearer <key>`. The [Python](sdk/examples/predict.py) and [JavaScript](sdk/examples/predict.mjs) examples read `MODELSERVE_KEY`. Use a single input without a leading batch dimension.

| Under `/api/v1` | Purpose |
| --- | --- |
| `GET /models` · `POST /models` | List models or register a multipart ONNX artifact |
| `POST /models/{id}/predict` | Predict with optional `budget_ms`, `version`, `priority`, `preference`, `minimum_quality` and `cache` |
| `POST /models/{id}/versions/{version}/predict` | Pin an explicit model version |
| `POST /inference/tensors` | Supply a model ID and numeric input |
| `GET /scheduler/decisions` · `PATCH /scheduler/config` | Inspect dispatch history or change policy |
| `GET /metrics` · `GET /events` · `GET /requests/{id}` | Read a snapshot, subscribe to live events or retrieve a retained trace |
| `POST /benchmarks` · `GET /benchmarks/{id}/export` | Launch a comparison or download results |
| `GET /predictor` · `POST /predictor/train` | Inspect held-out evaluation or profile and retrain |

Health probes live at `/health` and `/ready`. The root `/metrics` endpoint exposes Prometheus text. [Full API guide](docs/api.md)

## Measured results

One CPU experiment replayed bursts of eight requests at **160 offered requests/s**, with a **15 ms** objective, two worker slots, one ONNX thread per session and a maximum batch size of eight. Each policy ran three times for three seconds on the same TinyConv input. The table shows means over runs. Timeouts are totals across each policy's 1,440 requests.

| Policy | Successful /s | On time /s | p95 latency | Timeouts |
| --- | ---: | ---: | ---: | ---: |
| Individual FIFO | 156.44 | 153.56 | 2.374 ms | 32 |
| Earliest deadline | 156.44 | 153.33 | 2.467 ms | 32 |
| Static batching | 160.00 | 160.00 | 1.778 ms | 0 |
| Adaptive batching | 160.00 | 160.00 | 1.839 ms | 0 |
| ML scheduling | 160.00 | 159.89 | 4.788 ms | 0 |

![Measured latency and goodput across five scheduling policies](experiments/comparison.png)

**Static batching worked particularly well here.** Each burst already filled one batch. Repeated candidate scoring added overhead on a very small model. Across 7,200 offered requests there were 64 timeouts, no overload rejections, no other execution errors and no generator drops. Successful latency excludes timeouts. Windows scheduling also delayed the load generator by roughly 16–20 ms at p95, so these in-process results cannot establish network latency or a real-time guarantee.

The latency study used **5,760 measurements**, split by complete runs into five training, one validation and two test runs. Gradient boosting achieved **0.00857 ms MAE** against **0.00890 ms** for the lookup table. The nominal 95th percentile covered **94.38%** of held-out executions. Joint scoring cost about **64.5 µs** per example on this host, enough to matter for tiny graphs.

[Request CSV](experiments/requests.csv) · [Run summaries](experiments/benchmark.json) · [Profile dataset](experiments/measurements.csv) · [Fitted predictor and metrics](experiments/predictor.json) · [Method and limitations](docs/research.md)

[Mixed-deadline and overload trials](docs/research.md#mixed-deadlines-and-overload) show the opposite trade-off. With requests spaced further apart, the individual policies met more deadlines than batching.

## Reproduce and test

Run these commands from the root. The experiment commands overwrite their corresponding files in `experiments/`. The console's retrain action stores separate results in the instance data directory.

```sh
uv run --frozen --extra cpu pytest -q
uv run --frozen --extra cpu ruff check backend engine ml benchmarks observability scripts sdk tests
uv run --frozen --extra cpu mypy engine ml backend/app benchmarks observability
uv run --frozen --extra cpu python -m scripts.profile
uv run --frozen --extra cpu python -m scripts.benchmark
uv run --frozen --extra cpu python -m scripts.stress
```

```sh
cd frontend
npm ci
npm run check
npm run build
npx playwright install chromium
npm test
```

Browser tests target a running local-mode instance at `http://127.0.0.1:3000`. They create a temporary model and key and run a short benchmark. On Windows the test configuration uses installed Chrome. Use a disposable instance.

## Repository map

| Folder | Responsibility |
| --- | --- |
| [engine](engine/) | Bounded queue, scheduling, batch construction, preprocessing and runtime sessions |
| [backend](backend/app/) | FastAPI routes, access control, SQLAlchemy registry and background jobs |
| [ml](ml/) | Hardware profiling, feature extraction, evaluation and tree serialization |
| [benchmarks](benchmarks/) | Open-loop replay and Locust HTTP workload |
| [frontend](frontend/) | Next.js App Router, TypeScript, Tailwind, React Query, Recharts and SSE |
| [observability](observability/) · [infrastructure](infrastructure/) | Live metrics, traces, Prometheus, Grafana and Caddy |
| [scripts](scripts/) · [tests](tests/) | Model training, exports, experiments and correctness checks |

[Verification checklist](docs/progress.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [License information](LICENSE)
