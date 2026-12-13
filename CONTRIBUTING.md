# Contributing

Start with the [source setup](README.md#quick-start) and [architecture](ARCHITECTURE.md). Keep HTTP and persistence outside the engine. Include a deterministic correctness test for scheduling changes and a numerical comparison for model adapters.

Run the [verification commands](README.md#reproduce-and-test) before submitting. Use Ruff for Python formatting and Prettier in `frontend/`. Run browser tests on a disposable local-mode instance. Never commit private weights, API keys, local data directories or user requests.

Describe the workload and include raw observations for performance claims. Report rejected, failed, late and timed-out calls separately. Label stored, simulated and live data clearly.
