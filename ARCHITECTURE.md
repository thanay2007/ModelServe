# Architecture

[Home](README.md) / Architecture · [API](docs/api.md) · [Research](docs/research.md)

## Boundary and ownership

One Uvicorn process owns one event loop, a bounded set of local worker slots and a shared pool of ONNX sessions. This makes queue capacity, cancellation and model replacement observable from one place. Starting multiple web processes would create independent queues and caches. Use one process per instance.

```mermaid
flowchart TB
 subgraph Control
   UI[Next.js console] --> Registry[Model and version service]
   Registry --> SQL[(PostgreSQL or SQLite)]
   Registry --> Disk[(Artifacts on disk)]
   UI --> Lab[Benchmark and profiling jobs]
 end
 subgraph Serving
   API[FastAPI] --> Auth[Identity and rate limit]
   Auth --> In[Resolve model and preprocess]
   In --> Queue[Bounded pending requests]
   Queue --> Policy[Policy and candidate selection]
   Policy --> Pool[Local worker slots]
   Pool --> Cache[Reference-counted session cache]
   Cache --> ORT[ONNX Runtime]
   ORT --> Future[One result future per input row]
 end
 subgraph Observability
   Sample[One-second sampler] --> Events[Server-sent events]
   Sample --> Prom[Prometheus]
   Prom --> Grafana
 end
 Auth -. counters .-> Redis[(Redis)]
 Registry --> In
 Disk --> Cache
 Lab --> Profiles[Measured profiles and fitted trees]
 Profiles --> Policy
 Pool --> Sample
 Events --> UI
```

## Request lifetime

1. The HTTP middleware records arrival with `perf_counter`. Authentication resolves the principal and applies a fixed-minute quota. Model metadata and token digests are indexed in memory.
2. Version resolution captures one manifest. Selection stays within a named compatible task group. The optional quality floor discards unknown or insufficient quality. Lowest latency ranks singleton estimates plus a cold-load penalty. The memory preference compares artifact size only.
3. Preprocessing validates a single sample. The optional exact cache hashes tenant, ID, version, checksum, shape and canonical tensor bytes. Only explicit opt-in requests read or populate the cache. The 128-entry cache expires after 30 seconds.
4. One list holds bounded pending requests. An event wakes worker coroutines. A dispatch pass builds temporary compatible groups, then selects and removes a batch without yielding. This avoids a queue lock and prevents two workers claiming the same request. Ordering is O(n log n) in the worst case. Limits matter.
5. The worker stacks tensors and submits blocking work to a bounded thread pool. Trusted sessions execute inside the process. Uploaded graphs run in spawned processes behind byte streams with a validation timeout, execution timeout and memory checks. The model loader verifies SHA-256 on cold load.
6. A successful runtime result has exactly one finite output row per request. The worker resolves the matching future by index. It skips cancelled futures without shifting other rows. Postprocessing and delivery remain per caller.
7. Counters, bounded diagnostic records and recent execution estimates update in memory. The UI receives snapshots each second. A fallback poll covers buffering proxies. Private inference inputs and outputs stay out of diagnostic records.

## Policies and overload

| Policy | Ordering and batch behavior |
| --- | --- |
| `fifo` | Oldest first, individual execution |
| `edf` | Earliest deadline, individual execution with aging and fairness |
| `static` | FIFO within a compatible group, bounded wait and batch cap |
| `adaptive` | Priority-adjusted deadlines, shorter singleton waits and the largest feasible batch |
| `ml` | Same constraints, then maximize batch size divided by conservative predicted execution time |

After three consecutive leading selections from one tenant, deadline ordering favors a waiting peer. Requests aged 100 ms move ahead of younger requests. Queue quotas also apply to FIFO and static policies. These are best-effort controls. They do not provide strict bandwidth partitions.

The scheduler considers powers of two and the available partial batch. It uses only free slots. It discounts elapsed time, estimated cold setup, estimated runtime and a 0.25 ms response allowance. If every time estimate misses, it attempts an immediate singleton while time remains. Expired queued calls receive 504. A dispatched operation can finish late. The caller stops waiting 50 ms after its objective. Session work may continue safely and its result is discarded.

The session cache estimates residency as the largest of three times file size, measured RSS growth, child RSS and 4 MiB. Candidate memory includes input and output headroom. Idle sessions are evicted least recently used first. This estimate cannot bound allocator arenas or activation peaks. Container limits provide an outer bound. Worker concurrency times intra-op threads is checked against the visible CPU count, with a two-slot minimum allowance.

## Registry and persistence

The control plane writes users, tokens, models, versions, profiles, predictor metadata, settings and benchmark summaries through SQLAlchemy. Immutable artifact paths live outside SQL. Model versions carry variant and inspection metadata in JSON. Deployment changes switch the default version, leaving previously captured references valid. Deletes retire uploaded files until graceful shutdown. A crash can leave orphaned files. Back up the data volume and SQL database together.

`Engine` can run without the dashboard or FastAPI. For a complete example see [the concurrency tests](tests/test_engine.py). The [load generator](benchmarks/load.py) creates independent engines so experiments never switch the live policy. These engines still compete for CPU and memory on the same host.

## Deliberate limits

Local workers share one execution configuration. Variant choice precedes batch-size optimization. There is no cross-machine placement solver, preemption, distributed queue, token generation or hardware autoscaling. No per-request SQL writes occur on the prediction path. The engine emits OpenTelemetry spans and Prometheus counters, a latency histogram and queue and worker gauges. External trace export is left to deployment integration.
