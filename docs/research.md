# Research notes

[Home](../README.md) / Research · [Design](../ARCHITECTURE.md) · [Verification](progress.md)

## Which ideas were adopted?

| Source | Problem and idea | ModelServe implementation and simplification |
| --- | --- | --- |
| [Gujarati et al., Clockwork, OSDI 2020](https://www.usenix.org/conference/osdi20/presentation/gujarati) | Reduce tail uncertainty by separating predictable execution from queuing and model loading. | [Scheduling](../engine/schedule.py) budgets execution and cold setup separately. Workers run under a general-purpose OS and cannot guarantee deadlines. |
| [Romero et al., INFaaS, USENIX ATC 2021](https://www.usenix.org/conference/atc21/presentation/romero) | Different model implementations and hardware have different cost, quality and latency trade-offs. | [Variant selection](../backend/app/catalog.py) restricts alternatives to a shared task, schema, dataset and label order. Routing is local. |
| [NVIDIA Triton dynamic batcher](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html) | A bounded wait can combine stateless requests into one execution. | [The engine](../engine/core.py) implements its own event-driven dispatch, cancellation and output mapping. No Triton server runs here. |
| [ONNX Runtime execution providers](https://onnxruntime.ai/docs/execution-providers/) and [thread tuning](https://onnxruntime.ai/docs/performance/tune-performance/threading.html) | Providers, thread pools and warm sessions affect observed execution cost. | [Runtime sessions](../engine/runtime.py) fix thread counts, disable spinning, test the graph and verify the requested provider. ONNX Runtime supplies graph optimization and kernels. |
| [MLCommons Inference](https://github.com/mlcommons/inference) | Controlled traffic, separate accuracy evaluation and repeatable measurement make results interpretable. | [Open-loop replay](../benchmarks/load.py) stores scheduled, issued and completed times. The workload and rules are project-specific. These results do not constitute an MLPerf submission. |

These are engineering adaptations. The project makes no novelty, paper-reproduction or industry performance claim. PyTorch trains the compact networks, ONNX Runtime performs quantization and inference, scikit-learn fits regressors, and NumPy performs numerical operations. The scheduler, compatibility checks, profiling pipeline and experiment harness are project code.

## Candidate selection

All timing arithmetic uses milliseconds after conversion from the monotonic clock. For candidate size `b` and the earliest included deadline `D`,

```text
slack_ms = 1000 × (D − now) − load_ms − predicted_execution_ms − response_allowance_ms
useful_capacity = b / predicted_execution_ms
```

Time already spent queuing is reflected in `D − now`. Double-counting that delay would incorrectly reduce slack. A candidate requires compatible inputs, a free slot, an allowed batch size and sufficient estimated memory. The ML policy prefers the highest capacity among candidates with nonnegative slack. The [architecture](../ARCHITECTURE.md) explains overload and fallback behavior.

## Profiling protocol

The bundled study uses six model artifacts and batch sizes 1, 2, 4, 8, 16 and 32. Each of eight randomly ordered sweeps warms each pair five times and records 20 individual synchronous `session.run` durations. The output is materialized on the host. Timing excludes queueing, tensor assembly and cold startup. Host CPU, available topology, runtime version, memory utilization and process RSS provide context. RSS includes the interpreter and other resident sessions.

The features are parameter count, file bytes, number of input elements, batch size and an INT8 indicator. Provider, hardware and checksum gate applicability. There is no evidence of transfer to unseen machines. CPU and memory samples are recorded for analysis and excluded from the fitted features. The scheduler incorporates recent execution time separately. The estimator does not train on future measurements of a pending request.

The first five sweeps train the models, the sixth validates them and the final two test them. This gives 3,600 / 720 / 1,440 observations. All configurations appear in each partition. The lookup baseline uses training observations only. The runtime profile table is refreshed from all observations after evaluation. The benchmark is a separate workload.

| Estimator | Test MAE (ms) | Test RMSE (ms) |
| --- | ---: | ---: |
| Global mean | 0.01353 | 0.02106 |
| Per-configuration lookup | 0.00890 | 0.01454 |
| Linear regression | 0.01055 | 0.01654 |
| Random forest | 0.00890 | 0.01449 |
| Gradient boosting | 0.00857 | 0.01439 |
| Quantile boosting (95th) | 0.02533 | 0.02816 |

The quantile model minimizes asymmetric pinball loss. Test coverage is 94.375% with a pinball loss of 0.00217 ms. The deployed reserve takes the maximum of the point prediction, quantile, measured p95 and recent mean. Coverage above describes the quantile estimator alone. The dual-tree evaluator, feature construction and record assembly averaged 64.5 µs per held-out row. These overheads can exceed the work of the smallest models. The JSON export stores numerical tree nodes and avoids Python object deserialization.

## Scheduling experiment

[Raw rows](../experiments/requests.csv) and [configuration](../experiments/benchmark.json) accompany the [comparison plot](../experiments/comparison.png). CPU was an AMD Ryzen 7 7840HS with 8 physical and 16 logical cores on Windows, using ONNX Runtime 1.23.2. Each trial offered 480 predictions in groups of eight, three trials per policy. All reused the same TinyConv input with prediction caching disabled.

Goodput divides successful calls meeting the 15 ms objective by elapsed trial time. Throughput includes successful late responses. Latency is issue-to-completion for successful calls. The time denominator includes the configured arrival window and any longer drain time. A missed generation slot is counted as unsent. This avoids silently lowering the intended load when concurrency is exhausted.

Static batching and rule-based scheduling both served all 160 offered requests/s on time on average. FIFO and EDF each timed out 32 calls in total. ML scheduling had higher p95 than static batching here. The data does not isolate a causal explanation. The model is small, the burst exactly matches the static batch cap and scoring multiple candidates is relatively expensive.

The generator shared a loop and host with the engine. The mean of per-run p95 issue lags ranged from 15.86 to 20.32 ms. This substantially limits interpretation of the arrival process. Even though each offered slot is recorded, the scheduler did not see perfectly timed arrivals. In-process latency excludes HTTP and network transfer. A separate Locust script can test the HTTP path.

## Mixed deadlines and overload

The [stress harness](../scripts/stress.py) uses the same compact classifier. Run `uv run --extra cpu python -m scripts.stress` to regenerate the [per-request observations](../experiments/stress.csv) and [summary](../experiments/stress.json). Each policy receives two two-second runs per scenario.

| Policy | Mixed budgets · on time / 400 | Mixed timeouts | Overload · accepted / 640 | Overload rejections |
| --- | ---: | ---: | ---: | ---: |
| FIFO | 396 | 0 | 80 | 560 |
| EDF | 398 | 0 | 83 | 557 |
| Static | 220 | 180 | 64 | 576 |
| Adaptive | 279 | 121 | 64 | 576 |
| ML | 337 | 63 | 92 | 548 |

The first workload alternates 5 and 50 ms budgets at 100 requests/s. The individual policies avoided intentional batching waits. Four FIFO and two EDF replies succeeded late. All other misses in that workload were queue timeouts. A configured wait is only a target because the event loop can resume later.

The overload trace schedules forty arrivals at each quarter-second boundary, with one worker and space for four pending requests. Calls may dispatch while the generator is still issuing a burst. All admitted calls completed on time. No generator slots were dropped in either scenario. These deliberately small trials illustrate admission behavior and are insufficient to infer saturation throughput.

## Further experiments

The UI can vary offered load, concurrency, budgets, burst patterns, mixed models and repetitions. The current stored study covers one offered rate and one host. Multi-host generalization, GPU comparisons, broad ablations, a full load sweep, held-out architectures and a comparison against Triton remain unmeasured. No simulated performance data is substituted.
