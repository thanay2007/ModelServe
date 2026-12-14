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
useful_capacity = b / (load_ms + predicted_execution_ms)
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

## Additional CPU experiments

Run `uv run --frozen --extra cpu python -m scripts.study` on the profiling host. Regenerate a matching predictor first with `scripts.profile` on different hardware. The study writes [summaries](../experiments/study.json), [33,552 individual arrivals](../experiments/study.jsonl.gz) and the plot below. Each configuration ran twice for one second. These short runs shared a laptop with other processes, including Docker builds. Interpret differences as observations on this host.

![Batch limits across three models and three arrival rates](../experiments/study.png)

At 768 offered requests per second, the digit CNN with batch limit one served about 694 requests per second on time, averaged over both runs. Limit eight served 768. The digit MLP already served 768 with limit one. Each burst contains eight arrivals, so a limit of sixteen can introduce additional waiting. The study also includes cold and warmed sessions with one, two and four workers.

At 360 offered requests per second, the variant comparison replayed all 360 held-out digit images in label-aligned order. It required a measured validation accuracy of at least 97%. Highest-quality selection achieved 98.06% accuracy on both runs, with 360 timely predictions per second. Automatic selection achieved 97.78% and 98.06%, also at 360 timely predictions per second. The fastest-estimate policy had one timeout in the first trial. Accuracy uses completed predictions only.

For the ablations, each trial offered 240 digit requests per second with alternating 3 and 30 ms objectives. The full ML policy averaged 127.5 timely predictions per second. Disabling the fitted predictor while retaining measured profiles achieved about 188.6. Limiting batches to one achieved 127.6, disabling deadline ranking and slack checks achieved 121.8, and fixing the model achieved 146.3. Scoring overhead and generator timing warrant longer follow-up runs before inferring causality.

## Device placement

Run the same script in the GPU environment with `PROVIDER=CUDA`. The [placement report](../experiments/placement.json) and [raw arrivals](../experiments/placement.jsonl.gz) cover TinyConv on Windows with an RTX 3050 Laptop GPU, ONNX Runtime 1.23.2 and one concurrent CUDA slot. Each pair of trials offered 480 calls in total under the rule-based policy. CPU-only placement returned 479 successes and one timeout. Preferred CUDA returned 480 successes. Automatic placement selected CPU for all 480 calls and all succeeded. The two CUDA p95 values were 21.30 and 21.01 ms. These measurements include batching delays and host scheduling. They do not establish a general speed advantage.

## HTTP checks

Run `uv run --frozen --extra cpu --extra load locust -f benchmarks/locustfile.py --headless -u 12 -r 4 -t 15s -H http://127.0.0.1:8000 --only-summary`. The first local CPU Docker run recorded 1,639 calls, four HTTP 504 responses and a client p95 of 35 ms. A second run recorded 2,018 calls with zero failures and a p95 of 32 ms. Both used a 150 ms server budget. The generator and Docker shared the same machine. These checks measure a bounded concurrent workload. A sustained saturation limit, cross-host generalization, held-out architectures and comparisons to external serving systems remain unmeasured.
