# Deployment guide

[Quick start](../README.md#quick-start) · [Security boundary](../SECURITY.md) · [Models](models.md)

## Local CPU

Use a 64-bit machine, two or more CPU cores and at least 4 GiB available to Docker for the compact demo. Allow more during builds, training or pretrained exports. These are planning estimates. One API process owns all local sessions. Do not scale Uvicorn worker count independently.

```sh
docker compose config --quiet
docker compose up -d --build --wait
docker compose ps
curl http://localhost:8000/ready
docker compose logs --tail 50 api
```

The web service listens on loopback port 3000 and the API on 8000. Use `WEB_PORT` and `API_PORT` to change the host ports and include the new browser origin in `ORIGINS`. PostgreSQL and Redis are internal only. The API runs Alembic before serving. SQL and filesystem state persist in separate named volumes. Preserve both and the original model files when moving hosts. Redis holds rate counters.

The native development path reads environment variables from the shell. Compose reads `.env`. Use URL-safe characters in the database password or supply a properly escaped managed database URL. On a persistent VM, use the same locked environment and run `alembic upgrade head` before starting one supervised API worker.

## Restricted public demo over HTTPS

1. Provision a persistent Linux VM with Docker Engine and Compose v2. Point a DNS record at it. Allow inbound TCP 80 and 443 and restrict administrative access. Keep the internal ports private.
2. Copy the repository to the VM, copy `.env.example` to `.env` and set `DOMAIN` to a real hostname without the scheme. Set long random database and Grafana passwords **before** creating the volumes. Use fresh volumes for a public demo, separate from any private instance.
3. Run the production overlay. It enforces demo mode, disables registration, configures the public origin and routes HTTP through Caddy. The proxy serves the API and event stream directly.

```sh
docker compose -f compose.yaml -f compose.production.yaml config --quiet
docker compose -f compose.yaml -f compose.production.yaml up --build -d --wait
```

4. Check the public homepage, run one prediction and verify that administrative requests return 403. Place additional connection and rate limits at your edge. The app's visitor quota can be shared behind a reverse proxy. Keep `/metrics` internal. Inspect service logs, resource limits and backup recovery before accepting traffic.

## Private mode

For a trusted private instance set `MODE=private` and temporarily `REGISTRATION=on`. Start behind a private network or a TLS proxy. Register your account with `POST /api/v1/auth/register` using JSON email and a password of at least twelve characters. Disable registration after provisioning. Promote a registered account and restart the API to refresh identity metadata. Use `EAGER_MODELS=iris,digit-cnn` to load selected active models on startup. For native Linux uploads install libseccomp2. The Docker images include it.

```sh
docker compose exec api python -m scripts.admin developer@example.org
docker compose up -d --force-recreate api
```

The console prompts for sign-in. Use **API keys** to create a 90-day key. Only its digest and prefix are retained. A browser sign-in token expires after 12 hours. To allow trusted uploads explicitly pass `UPLOADS=on` into the API container using a private Compose override. Demo mode always rejects uploads.

## Observability

Set `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://traces:4318/v1/traces` in the Compose environment to export spans to the bundled Jaeger service. An external OTLP HTTP collector can use its own full traces endpoint.

```sh
docker compose --profile observability up -d --wait
```

Visit [Prometheus](http://localhost:9090), [Grafana](http://localhost:3001) and [Jaeger](http://localhost:16686). The provisioned Grafana data source is named ModelServe. Use Explore to query `sum(rate(inference_requests_total{status="success"}[5m]))`, `inference_queue` and `inference_workers_busy`. Use the password configured in `GRAFANA_PASSWORD`. Jaeger keeps up to 2,000 traces in memory. Select service `modelserve` after sending a prediction.

## Optional NVIDIA path

Use a compatible driver, Docker with NVIDIA Container Toolkit, CUDA 12.8 and cuDNN 9 for this GPU profile. Check [ONNX Runtime's compatibility guide](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) before changing runtime versions.

```sh
docker compose -f compose.yaml -f compose.gpu.yaml up -d --build --wait
```

Native environments use `uv sync --frozen --extra gpu` and `PROVIDER=CUDA` with CUDA 12 and cuDNN 9 libraries on the search path. Use `CUDA_DEVICE` to select a device index. CPU and GPU wheels are mutually exclusive. Confirm the provider in an actual prediction response. Dynamic INT8 and uploaded graphs use CPU. The scheduler's preferred placement uses the validated model default. CPU forces host execution. Auto considers both validated configurations. Native Windows CUDA inference and CPU comparisons were [measured](research.md#device-placement). GPU container execution remains unverified.

## Separate frontend hosting

For Vercel choose `frontend` as project root and set build-time `API_ORIGIN` to your HTTPS backend, with no trailing slash. Include the exact frontend origin in backend `ORIGINS`. Use demo or private mode. The Python process needs persistent compute and disk. It must stay warm across invocations. If an intermediary buffers SSE the UI falls back to periodic snapshots. This deployment path has not been tested against a hosted Vercel account.

## Troubleshooting

- **Model unavailable** — inspect `GET /api/v1/models` and the selected version's status. A disabled model must be reactivated.
- **No compatible profile** — retrain on the serving host. Checksum, provider, runtime, hardware or batch differences disable the stored estimate.
- **403 on a local action** — check the browser origin, the instance mode and account role.
- **429 or 503** — inspect queue depth, tenant quota and session budget before retrying.
- **Docker cannot connect** — start Docker Desktop in Linux container mode and check `docker info`.
