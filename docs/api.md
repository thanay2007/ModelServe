# HTTP API

[Home](../README.md) / API · [Model contract](models.md) · [Interactive OpenAPI](http://localhost:8000/docs)

All application routes begin with `/api/v1`. Send JSON unless uploading a model. For a private deployment append `-H "Authorization: Bearer $MODELSERVE_KEY"` to curl requests.

```sh
curl http://localhost:8000/api/v1/models
curl -X POST http://localhost:8000/api/v1/models/sentiment/predict \
  -H 'Content-Type: application/json' -d '{"input":"This was excellent"}'
curl -X POST http://localhost:8000/api/v1/inference/tensors \
  -H 'Content-Type: application/json' -d '{"model":"linear","input":[0.1,0.7,-0.4]}'
curl -X POST http://localhost:8000/api/v1/models \
  -F name=my-iris -F task=tabular -F labels=setosa,versicolor,virginica -F file=@models/iris.onnx
```

Image input accepts a PNG, JPEG or WebP data URL, base64 string or numeric tensor. Text input accepts a string. Numeric inputs have no leading batch axis. Generated examples in the playground use the selected model and payload.

## Publish a model from Python

Start ModelServe using the [quick start](../README.md#quick-start). Run this example from the repository root with the project's Python environment. A separate application can copy [the client module](../sdk/python/modelserve.py) and install `httpx`. Set `MODELSERVE_URL` to the server origin. Local mode grants administrator access on loopback. On a private server, the administrator enables uploads and creates a full account key in **API keys**. Store it in the publishing environment as `MODELSERVE_KEY`. The public demo accepts predictions on its curated models only.

### 1. Publish once

Export your trained model as a [supported ONNX file](models.md). This example uses the included flower classifier. Its four measurements are sepal length, sepal width, petal length and petal width, in centimeters. The label order must match the model's output columns.

```python
import os
from sdk.python.modelserve import ModelServe

url = os.getenv("MODELSERVE_URL", "http://127.0.0.1:8000")
publisher = ModelServe(url, os.getenv("MODELSERVE_KEY"))
labels = ["setosa", "versicolor", "virginica"]
model = publisher.upload("flowers", "models/iris.onnx", labels=labels)
print(model["status"], model["version"], url + model["predict_path"])
publisher.warm("flowers")
app_key = publisher.prediction_key("flowers")
```

The client sends the file and metadata to `POST /api/v1/models`. ModelServe inspects the graph, runs test inputs in an isolated process, saves the file and activates version 1. Its shared prediction route looks up the model by name. The example prints `Active 1 http://127.0.0.1:8000/api/v1/models/flowers/predict`. Warming loads the session ahead of the first request. A later restart or eviction can require another load.

Save `app_key` in your application's server-side secret store as `FLOWERS_KEY`. It authorizes prediction on the active version of flowers. You can also select **Predict only · flowers** in **API keys** and create a key there. Keys expire after 90 days and can be revoked early.

### 2. Predict many times

Your application's backend sends one flower at a time. The prediction endpoint accepts the same request from any language.

```python
import os
import httpx

url = os.getenv("MODELSERVE_URL", "http://127.0.0.1:8000")
response = httpx.post(
    url + "/api/v1/models/flowers/predict",
    headers={"Authorization": "Bearer " + os.environ["FLOWERS_KEY"]},
    json={"input": [5.1, 3.5, 1.4, 0.2], "budget_ms": 5000},
    timeout=10,
)
response.raise_for_status()
result = response.json()
print(result["prediction"]["scores"][0]["label"])  # setosa
print(result["request_id"], result["version"], result["latency_ms"])
```

Use the request ID in **Overview → Recent requests** to see where time went. ModelServe may combine several compatible requests into one batch. Each caller gets its own output. With no class labels configured, read `result["prediction"]["values"]` for raw numbers.

### 3. Release an update

Run this from the publisher environment after training the next version. Use the same input and label conventions for existing clients.

```python
updated = publisher.upload("flowers", "flowers-v2.onnx", labels=labels, new_version=True)
publisher.warm("flowers")
print(updated["version"])
# If you need the previous version, run publisher.rollback("flowers").
```

The app keeps the same URL and key. New requests use the newly activated version. Requests already queued keep their original model. A failed validation leaves the current version serving. Deleting the model revokes its prediction keys. Use a fresh model ID for a new project.

## Prediction options

| Prediction option | Behavior |
| --- | --- |
| `version` | Positive integer, or omit to use the active default |
| `budget_ms` | 1 through 10,000 ms from server arrival |
| `priority` | 0–3, used to adjust ordering in adaptive policies |
| `preference` | `explicit` by default. `quality`, `fastest`, `smallest` and `auto` compare eligible candidates by measured accuracy, estimated time, memory and predicted throughput respectively. |
| `minimum_quality` | Accuracy fraction in [0,1]. Unknown quality fails the constraint. |
| `cache` | Defaults to false. Opt in only for non-sensitive deterministic results. |

A successful call includes `prediction`, `request_id`, model and variant identifiers, `provider`, `worker`, `batch_size`, `policy`, `on_time`, `cached` and timing fields in milliseconds. A cache hit reports zero batch size. Queue time includes scheduling. Server latency excludes final response serialization and network transit. Lookup by request ID is scoped to the current tenant or an administrator.

| Group | Other routes |
| --- | --- |
| Authentication | `POST /auth/register` when enabled, `POST /auth/login`, `GET /auth/me`, `GET/POST /api-keys`, `DELETE /api-keys/{id}` |
| Lifecycle | `GET/PATCH/DELETE /models/{id}`, `GET/POST /models/{id}/versions`, `POST /models/{id}/{activate,deactivate,rollback,validate,profile}` |
| Profiling | `GET /models/{id}/profiles`, `GET /profiles/{id}`, `GET /predictor/estimate?model=iris&batch=4` |
| Scheduling | `GET /scheduler/{config,queues,policies,decisions}`, `GET /workers`, `GET /workers/{id}/metrics` |
| Experiments | `GET /benchmarks/{id}/results`, `POST /benchmarks/{id}/cancel`, `GET /benchmarks/{id}/export?format=csv` |
| Telemetry | `GET /system/hardware`, `GET /system/logs`, `GET /events`, `POST /demo` |

```sh
curl -X POST http://localhost:8000/api/v1/benchmarks \
  -H 'Content-Type: application/json' \
  -d '{"model":"iris","policies":["fifo","adaptive"],"pattern":"bursts","rate":80,"duration":3,"repetitions":2,"seed":42}'
```

Use the returned ID to retrieve results. Optional `trace` is a list of arrival offsets in seconds within the duration. One administrative experiment runs at a time. Reports retain raw rows outside SQL.

Errors use an `error` string. Malformed JSON returns 400, credentials 401/403, unknown resources 404, conflicting lifecycle actions 409, oversized bodies 413 and schema or quality failures 422. Tenant quotas return 429, capacity failures 503 and expired requests 504. For 429 and 503 respect `Retry-After` and apply bounded backoff.
