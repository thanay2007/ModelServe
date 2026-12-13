import { useState } from "react";
import { Play, Download, RefreshCcw } from "lucide-react";
import {
  Model,
  Row,
  fmt,
  api,
  headers,
  useRun,
  useData,
  policies,
} from "@/lib/api";
import { Panel, Chart, Fields, Stats, Empty } from "@/components/shared";
import { Button } from "@/components/ui/button";
import {
  ResponsiveContainer,
  ScatterChart,
  Scatter,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
} from "recharts";
function Table({
  cols,
  rows,
}: {
  cols: string[];
  rows: (string | number)[][];
}) {
  return (
    <div className="scroll">
      <table>
        <thead>
          <tr>
            {cols.map((k) => (
              <th key={k}>{k}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              {r.map((v, j) => (
                <td key={j}>{v}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function Benchmarks({
  models,
  admin,
}: {
  models: Model[];
  admin: boolean;
}) {
  const { data } = useData<Row[]>("benchmarks", 2000);
  const [id, select] = useState(""),
    [metric, change] = useState("p95");
  const { run, busy } = useRun();
  const job = data?.find((j) => j.id === id) || data?.[0];
  const running = job?.status === "Running";
  function download(type: string) {
    run(async () => {
      const res = await fetch(
        "/api/v1/benchmarks/" + job?.id + "/export?format=" + type,
        { headers: headers() },
      );
      if (!res.ok) throw Error("Export unavailable");
      const a = document.createElement("a");
      a.href = URL.createObjectURL(await res.blob());
      a.download = "modelserve-" + job?.id + "." + type;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    });
  }
  return (
    <>
      {admin && (
        <Panel title="New comparison">
          <form
            className="stack"
            onSubmit={(e) => {
              e.preventDefault();
              const f = new FormData(e.currentTarget),
                body = {
                  ...Object.fromEntries(f),
                  minimum_quality: f.get("minimum_quality") || null,
                  policies: f.getAll("policies"),
                };
              run(async () => {
                const r = await api("benchmarks", "POST", body);
                select(r.id);
              }, "Benchmark started");
            }}
          >
            <div className="formgrid">
              <label>
                Model
                <select name="model">
                  {models
                    .filter((m) => m.trusted && m.active && m.sample != null)
                    .map((m) => (
                      <option key={m.id}>{m.id}</option>
                    ))}
                </select>
              </label>
              <label>
                Workload
                <select name="pattern">
                  {[
                    "bursts",
                    "steady",
                    "poisson",
                    "variable",
                    "mixed deadlines",
                    "mixed models",
                    "cold",
                  ].map((s) => (
                    <option key={s}>{s}</option>
                  ))}
                </select>
              </label>
              <label>
                Input dataset
                <select name="dataset">
                  <option value="sample">Model sample</option>
                  <option value="digits">Held-out digits</option>
                  <option value="text lengths">Variable text lengths</option>
                </select>
              </label>
              <label>
                Variant selection
                <select name="preference">
                  <option value="explicit">Selected model</option>
                  <option value="quality">Highest quality</option>
                  <option value="fastest">Lowest latency</option>
                  <option value="auto">Automatic</option>
                </select>
              </label>
              <label>
                Minimum validation accuracy (0–1)
                <input
                  name="minimum_quality"
                  type="number"
                  min="0"
                  max="1"
                  step="0.001"
                  placeholder="Optional"
                />
              </label>
              {Object.entries({
                rate: ["Requests / second", 100, 1000],
                duration: ["Seconds per policy", 3, 30],
                budget_ms: ["Budget (ms)", 100, 5000],
                repetitions: ["Repetitions", 1, 5],
                concurrency: ["Max concurrent", 128, 512],
                seed: ["Random seed", 42, 99999],
              }).map(([k, [label, v, max]]) => (
                <label key={k}>
                  {label}
                  <input
                    name={k}
                    type="number"
                    required
                    min={1}
                    max={max}
                    defaultValue={v}
                  />
                </label>
              ))}
            </div>
            <div className="row wraprow">
              {Object.entries(policies).map(([k, v]) => (
                <label key={k} className="checkbox">
                  <input
                    name="policies"
                    type="checkbox"
                    value={k}
                    defaultChecked={k !== "edf"}
                  />
                  {v}
                </label>
              ))}
            </div>
            <Button disabled={busy || running}>
              <Play />
              Run benchmark
            </Button>
          </form>
        </Panel>
      )}
      {job && (
        <Panel
          title={
            job.status === "Stored"
              ? "Stored CPU benchmark"
              : "Benchmark report"
          }
          action={
            <select
              aria-label="Benchmark report"
              onChange={(e) => select(e.target.value)}
              value={job.id}
            >
              {data?.map((j) => (
                <option key={j.id} value={j.id}>
                  {j.id === "reference"
                    ? "Reference run"
                    : j.config.model +
                      " · " +
                      j.id.slice(0, 6) +
                      " · " +
                      j.status}
                </option>
              ))}
            </select>
          }
        >
          <p>
            {job.config.model} · {job.config.pattern} · {job.config.rate} req/s
            · {job.config.duration}s · {job.config.budget_ms} ms budget ·{" "}
            {job.hardware.provider} · {job.config.repetitions} repetition(s)
          </p>
          {running ? (
            <div className="between">
              <progress
                value={job.results.length}
                max={job.config.policies.length * job.config.repetitions}
              />
              {job.current}
              <Button
                variant="danger"
                onClick={() =>
                  run(
                    () => api("benchmarks/" + job.id + "/cancel", "POST"),
                    "Cancellation requested",
                  )
                }
              >
                Cancel
              </Button>
            </div>
          ) : (
            <div className="row wraprow">
              {["csv", "json"].map((s) => (
                <Button
                  key={s}
                  size="sm"
                  variant="outline"
                  onClick={() => download(s)}
                >
                  <Download />
                  {s.toUpperCase()}
                </Button>
              ))}
            </div>
          )}
          {!!job.results.length && (
            <>
              <div className="between">
                <h3>Policy comparison</h3>
                <select
                  aria-label="Comparison metric"
                  value={metric}
                  onChange={(e) => change(e.target.value)}
                >
                  {Object.entries({
                    p95: "p95 latency (ms)",
                    throughput: "Throughput /s",
                    goodput: "Goodput /s",
                    mean_cpu: "CPU (%)",
                    max_queue: "Peak queue",
                    mean_queue_ms: "Mean wait (ms)",
                    issue_lag_p95: "Issue lag p95 (ms)",
                    miss_rate: "Miss fraction",
                    accuracy: "Accuracy on completed predictions",
                    prediction_mae_ms: "Prediction error (ms)",
                    mean_scheduling_ms: "Scheduling time (ms)",
                  }).map(([k, v]) => (
                    <option key={k} value={k}>
                      {v}
                    </option>
                  ))}
                </select>
              </div>
              <Chart
                data={job.results.map((r: Row) => ({
                  ...r,
                  label: r.policy + " " + (r.repeat + 1),
                }))}
                x="label"
                series={[metric]}
                bars
              />
              <details className="inset">
                <summary className="cursor-pointer">
                  Throughput, latency and batch sizes
                </summary>
                <p>
                  Each point represents one run. Move right for more successful
                  requests per second and down for lower p95 latency.
                </p>
                <div style={{ height: 220 }}>
                  <ResponsiveContainer>
                    <ScatterChart>
                      <CartesianGrid stroke="var(--line)" />
                      <XAxis
                        dataKey="throughput"
                        name="Throughput"
                        unit="/s"
                        type="number"
                        domain={["auto", "auto"]}
                        tick={{ fontSize: 11 }}
                      />
                      <YAxis
                        dataKey="p95"
                        type="number"
                        unit="ms"
                        name="p95"
                        tick={{ fontSize: 11 }}
                      />
                      <Tooltip
                        content={({ active, payload }) => {
                          const r = payload?.[0]?.payload;
                          return active && r ? (
                            <div className="panel">
                              {policies[r.policy]} · Run {r.repeat + 1}
                              <p>
                                {fmt(r.throughput)} /s · {fmt(r.p95)} ms
                              </p>
                            </div>
                          ) : null;
                        }}
                      />
                      {Object.keys(policies).map((k, i) => (
                        <Scatter
                          key={k}
                          name={policies[k]}
                          data={job.results.filter(
                            (r: Row) => r.policy === k && r.p95 != null,
                          )}
                          fill={
                            [
                              "#3259f5",
                              "#a268f5",
                              "#0abca2",
                              "#ef8c44",
                              "#ef5f94",
                            ][i]
                          }
                          isAnimationActive={false}
                        />
                      ))}
                    </ScatterChart>
                  </ResponsiveContainer>
                </div>
                <Table
                  cols={[
                    "Policy",
                    "Successful requests by batch size",
                    "Peak RSS (MB)",
                    "Max queue",
                  ]}
                  rows={job.results.map((r: Row) => [
                    policies[r.policy] + " · " + (r.repeat + 1),
                    Object.entries(r.batches)
                      .map(([b, count]) => count + " at size " + b)
                      .join(", "),
                    r.peak_rss == null ? "—" : fmt(r.peak_rss / 1048576),
                    r.max_queue,
                  ])}
                />
              </details>
              <Table
                cols={[
                  "Policy",
                  "Offered",
                  "Served /s",
                  "On time /s",
                  "p50 ms",
                  "p95 ms",
                  "p99 ms",
                  "Late",
                  "Rejected",
                  "Timeout",
                  "Errors",
                  "Unsent",
                ]}
                rows={job.results.map((r: Row) => [
                  r.policy + " · " + (r.repeat + 1),
                  r.offered,
                  fmt(r.throughput),
                  fmt(r.goodput),
                  fmt(r.p50),
                  fmt(r.p95),
                  fmt(r.p99),
                  r.violations,
                  r.rejected,
                  r.timeouts,
                  r.errors,
                  r.dropped,
                ])}
              />
              <p>
                Latency covers successful calls from issue to completion inside
                the engine. Export raw data to inspect scheduling delays and
                generator lag.
              </p>
            </>
          )}
        </Panel>
      )}
    </>
  );
}
export function Predictor({
  models,
  admin,
}: {
  models: Model[];
  admin: boolean;
}) {
  const { data: d } = useData("predictor", 5000),
    [id, pick] = useState("digit-cnn"),
    [n, size] = useState(4);
  const { run, busy } = useRun();
  const est = useData("predictor/estimate?model=" + id + "&batch=" + n, 5000)
    .data?.estimate;
  if (!d?.scores) return <Empty>Waiting for a profile dataset.</Empty>;
  const q = d.scores.find((s: Row) => s.name === "Quantile 95");
  const match = d.profiles.find((r: Row) => r.model === id && r.batch === n);
  return (
    <>
      <Panel
        title="Execution time estimator"
        action={
          admin && (
            <Button
              disabled={busy || d.training}
              onClick={() =>
                run(
                  () => api("predictor/train", "POST"),
                  "Profiling and training started",
                )
              }
            >
              <RefreshCcw />
              {d.training ? "Training…" : "Retrain locally"}
            </Button>
          )
        }
      >
        <p>
          Gradient boosting · {d.hardware.provider} · {d.hardware.cpu} ·{" "}
          {d.runs} runs
        </p>
        {!d.compatible && (
          <p className="warning">
            This stored profile was measured on different hardware or software.
            Live scheduling uses fallback estimates.
          </p>
        )}
        {d.training_error && <p className="warning">{d.training_error}</p>}
        {admin && d.versions.length > 0 && (
          <label>
            Activate a trained predictor
            <select
              value={d.version}
              disabled={busy || d.training}
              onChange={(e) => {
                const version = e.target.value;
                run(
                  () =>
                    api("predictor/versions/" + version + "/activate", "POST"),
                  "Predictor activated",
                );
              }}
            >
              {d.versions.map((v: string) => (
                <option key={v}>{v}</option>
              ))}
            </select>
          </label>
        )}
        <Stats
          items={[
            ["Measurements", fmt(d.count)],
            ["Held out", fmt(d.test.length)],
            ["p95 coverage", fmt(q.coverage * 100) + "%"],
            ["Predictor overhead", fmt(d.overhead_us) + " µs"],
          ]}
        />
        <div className="formgrid">
          <label>
            Model
            <select value={id} onChange={(e) => pick(e.target.value)}>
              {models.map((m) => (
                <option key={m.id}>{m.id}</option>
              ))}
            </select>
          </label>
          <label>
            Batch size
            <select value={n} onChange={(e) => size(+e.target.value)}>
              {[1, 2, 4, 8, 16, 32].map((k) => (
                <option key={k}>{k}</option>
              ))}
            </select>
          </label>
        </div>
        <Fields
          data={{
            "Predicted latency": est
              ? fmt(est.predicted, 5) + " ms"
              : "No compatible profile",
            "Conservative estimate": est ? fmt(est.upper, 5) + " ms" : "—",
            "Stored mean": match ? fmt(match.mean, 5) + " ms" : "Unmeasured",
            "Predictor version": d.version,
          }}
        />
      </Panel>
      <div className="split">
        <Panel title="Predicted vs. measured">
          <p>Measured time on the x-axis, predicted time on the y-axis (ms).</p>
          <div style={{ height: 235 }}>
            <ResponsiveContainer>
              <ScatterChart>
                <CartesianGrid stroke="var(--line)" />
                <XAxis type="number" dataKey="actual" tick={{ fontSize: 10 }} />
                <YAxis
                  type="number"
                  dataKey="predicted"
                  tick={{ fontSize: 10 }}
                />
                <Tooltip />
                <Scatter
                  data={d.test}
                  fill="#3765ff"
                  fillOpacity={0.48}
                  isAnimationActive={false}
                />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </Panel>
        <Panel title="Feature importance">
          <p>Relative contribution to the fitted point estimator.</p>
          <Chart
            bars
            x="feature"
            series={["weight"]}
            data={d.features.map((feature: string, i: number) => ({
              feature,
              weight: d.importance[i],
            }))}
          />
        </Panel>
      </div>
      <Panel title="Errors by batch size">
        <p>
          Mean absolute error for {id} in milliseconds on held-out runs. Select
          a different model above to compare its profile.
        </p>
        {d.test.some((r: Row) => r.model === id) ? (
          <Chart
            bars
            height={160}
            x="batch"
            series={["mae"]}
            data={d.profiles
              .filter((p: Row) => p.model === id)
              .map((p: Row) => {
                const rows = d.test.filter(
                  (r: Row) => r.model === id && r.batch === p.batch,
                );
                return {
                  batch: p.batch,
                  mae:
                    rows.reduce(
                      (sum: number, r: Row) =>
                        sum + Math.abs(r.actual - r.predicted),
                      0,
                    ) / rows.length,
                };
              })}
          />
        ) : (
          <Empty>No held-out runs for this model.</Empty>
        )}
      </Panel>
      <Panel title="Held-out evaluation">
        <p>
          Two complete runs held out for testing. Lower error is better.
          Coverage measures the fraction below each estimate.
        </p>
        <Table
          cols={[
            "Estimator",
            "MAE (ms)",
            "RMSE (ms)",
            "Relative error",
            "Coverage",
            "Pinball loss",
          ]}
          rows={d.scores.map((s: Row) => [
            s.name,
            fmt(s.mae, 5),
            fmt(s.rmse, 5),
            fmt(s.relative * 100) + "%",
            fmt(s.coverage * 100) + "%",
            fmt(s.pinball, 6),
          ])}
        />
      </Panel>
    </>
  );
}
