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

| Prediction option | Behavior |
| --- | --- |
| `version` | Positive integer, or omit to use the active default |
| `budget_ms` | 1 through 10,000 ms from server arrival |
| `priority` | 0–3, used to adjust ordering in adaptive policies |
| `preference` | `explicit` by default. `quality`, `fastest`, `smallest` and `auto` operate on compatible groups. Auto uses estimated latency. |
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
