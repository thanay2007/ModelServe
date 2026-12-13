import { useState } from "react";
import {
  ArrowRight,
  Box,
  Clock3,
  Activity,
  CheckCheck,
  PlayCircle,
  Layers,
  Server,
  Settings2,
  X,
} from "lucide-react";
import { Row, Model, api, fmt, policies, bytes, useRun } from "@/lib/api";
import { Panel, Chart, Empty, Fields, Stats } from "@/components/shared";
import { Button } from "@/components/ui/button";

export function Overview({ data: d, models }: { data: Row; models: Model[] }) {
  const [range, set] = useState(60),
    [search, filter] = useState(""),
    [selected, pick] = useState<Row>(),
    [status, change] = useState("");
  const history = d.history.slice(-range).map((r: Row) => ({
    ...r,
    time: new Date(r.at * 1000).toLocaleTimeString("en-GB"),
  }));
  const t = d.totals;
  const rows = d.logs.filter(
    (r: Row) =>
      (r.request_id + " " + r.worker + " " + r.model_id).includes(search) &&
      (!status || status === r.status),
  );
  const lastSample = history.findLast((r: Row) => r.p95 != null);
  const items = [
    ["Requests served", fmt(t.success || 0), Activity, "blue"],
    ["Throughput", fmt(d.rps) + " /s", PlayCircle, "green"],
    [
      "Last p95 latency",
      !lastSample ? "—" : fmt(lastSample.p95) + " ms",
      Clock3,
      "orange",
    ],
    ["Active models", models.filter((m) => m.active).length, Box, "violet"],
  ];
  return (
    <>
      <div className="kpis">
        {items.map(([title, value, I, color]: any) => (
          <section key={title} className="panel">
            <div className="row">
              <span className={"tile " + color}>
                <I />
              </span>
              {title}
            </div>
            <b>{value}</b>
          </section>
        ))}
      </div>
      <div className="split wide">
        <Panel
          title="Request traffic"
          action={
            <select
              aria-label="Time range"
              value={range}
              onChange={(e) => set(+e.target.value)}
            >
              <option value={60}>Last minute</option>
              <option value={300}>5 minutes</option>
              <option value={900}>15 minutes</option>
            </select>
          }
        >
          <div className="legend">
            <span />
            Throughput <span />
            Goodput · requests/s
          </div>
          <Chart data={history} x="time" series={["rps", "goodput"]} />
        </Panel>
        <Panel
          title="Resources"
          action={<span className="badge">{d.hardware.provider}</span>}
        >
          <Meter label="CPU usage" n={d.cpu} />
          <Meter label="System memory" n={d.memory} />
          <Fields
            data={{
              "Process memory": bytes(d.rss),
              "Busy workers": d.busy + " / " + d.workers.length,
              "In queue": d.queue,
              "Loaded sessions": d.loaded.length,
              "Rolling execution error":
                d.prediction_mae_ms == null
                  ? "—"
                  : fmt(d.prediction_mae_ms, 4) + " ms",
            }}
          />
        </Panel>
      </div>
      <Panel
        title="Server latency"
        action={<small>Successful requests · ms</small>}
      >
        <div className="legend">
          <span />
          p50 <span />
          p95 <span />
          p99
        </div>
        {history.some((r: Row) => r.p50 != null) ? (
          <Chart
            data={history}
            x="time"
            series={["p50", "p95", "p99"]}
            height={165}
          />
        ) : (
          <Empty>Send a request to measure latency in this window.</Empty>
        )}
        <Stats
          items={[
            [
              "On time",
              t.success ? fmt(((t.good || 0) / t.success) * 100, 1) + "%" : "—",
            ],
            ["Rejected", t.rejected || 0],
            ["Timed out", t.timeout || 0],
            ["Failed", t.failed || 0],
          ]}
        />
      </Panel>
      <Panel
        title="Recent requests"
        action={
          <div className="row">
            <input
              aria-label="Search traces"
              placeholder="ID, model or worker"
              value={search}
              onChange={(e) => filter(e.target.value)}
            />
            <select
              aria-label="Status"
              onChange={(e) => change(e.target.value)}
            >
              <option value="">All statuses</option>
              {["success", "failed", "cancelled", "timeout", "rejected"].map(
                (v) => (
                  <option key={v}>{v}</option>
                ),
              )}
            </select>
          </div>
        }
      >
        {selected && (
          <div className="inset">
            <div className="between">
              <code>{selected.request_id}</code>
              <button onClick={() => pick(undefined)} aria-label="Close trace">
                <X />
              </button>
            </div>
            <p>
              {selected.worker || selected.status} · {fmt(selected.latency_ms)}{" "}
              ms total
            </p>
            {[
              "preprocess_ms",
              "queue_ms",
              "setup_ms",
              "execution_ms",
              "postprocess_ms",
            ]
              .filter((k) => selected[k] != null)
              .map((k, i, keys) => (
                <div key={k} className="trace">
                  <span>{k.split("_")[0]}</span>
                  <div>
                    <div
                      style={{
                        marginLeft:
                          (100 *
                            keys
                              .slice(0, i)
                              .reduce((sum, key) => sum + selected[key], 0)) /
                            selected.latency_ms +
                          "%",
                        width:
                          Math.min(
                            100,
                            (selected[k] / selected.latency_ms) * 100,
                          ) + "%",
                      }}
                    />
                  </div>
                  {fmt(selected[k], 4)} ms
                </div>
              ))}
          </div>
        )}
        {!rows.length ? (
          <Empty>No matching requests in the latest 40 traces.</Empty>
        ) : (
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  {[
                    "Time",
                    "Request ID",
                    "Model",
                    "Status",
                    "Batch",
                    "Latency",
                  ].map((k) => (
                    <th key={k}>{k}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((r: Row) => (
                  <tr key={r.request_id}>
                    <td>{new Date(r.at * 1000).toLocaleTimeString()}</td>
                    <td>
                      <button className="link" onClick={() => pick(r)}>
                        {r.request_id.slice(0, 10)}
                      </button>
                    </td>
                    <td>{r.model_id}</td>
                    <td>
                      <span
                        className={
                          "badge " + (r.status === "success" ? "ok" : "")
                        }
                      >
                        {r.status}
                      </span>
                    </td>
                    <td>{r.batch_size ?? "—"}</td>
                    <td>{fmt(r.latency_ms)} ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>
    </>
  );
}
function Meter({ n, label }: { n: number; label: string }) {
  return (
    <div className="meter">
      <div className="between">
        {label}
        <strong>{fmt(n, 1)}%</strong>
      </div>
      <div>
        <div style={{ width: n + "%" }} />
      </div>
    </div>
  );
}

export function Scheduler({ data: d, admin }: { data: Row; admin: boolean }) {
  const [edit, toggle] = useState(false),
    [detail, pick] = useState<Row>();
  const { run, busy } = useRun();
  const c = d.config,
    t = d.totals;
  const stages = [
    [Activity, "Received", t.incoming || 0],
    [Layers, "Queued", d.queue],
    [Box, "Batches", t.batches || 0],
    [Server, "Busy workers", d.busy],
    [CheckCheck, "Served", t.success || 0],
  ];
  const selected = detail || d.decisions[0];
  return (
    <>
      <Panel
        title="Request flow"
        action={
          admin ? (
            <Button size="sm" variant="outline" onClick={() => toggle(!edit)}>
              <Settings2 /> {edit ? "Close" : "Configure"}
            </Button>
          ) : null
        }
      >
        {edit && (
          <form
            className="inset stack"
            onSubmit={(e) => {
              e.preventDefault();
              const cfg = Object.fromEntries(
                Array.from(new FormData(e.currentTarget), ([k, v]) => [
                  k,
                  ["policy", "placement", "overload"].includes(k) ? v : +v,
                ]),
              );
              run(async () => {
                await api("scheduler/config", "PATCH", cfg);
                toggle(false);
              }, "Scheduler updated");
            }}
          >
            <label>
              Dispatch policy
              <select name="policy" defaultValue={c.policy}>
                {Object.entries(policies).map(([k, v]) => (
                  <option value={k} key={k}>
                    {v}
                  </option>
                ))}
              </select>
            </label>
            <div className="formgrid">
              <label>
                Execution provider
                <select name="placement" defaultValue={c.placement}>
                  <option value="preferred">Model default</option>
                  <option value="cpu">CPU only</option>
                  <option value="auto">Compare available providers</option>
                </select>
              </label>
              <label>
                When no estimate meets the deadline
                <select name="overload" defaultValue={c.overload}>
                  <option value="best_effort">Dispatch immediately</option>
                  <option value="reject">Reject request</option>
                </select>
              </label>
              {Object.entries({
                batch: "Max batch size",
                delay_ms: "Max wait (ms)",
                capacity: "Queue capacity",
                quota: "Per-user queue limit",
                budget_ms: "Default budget (ms)",
                workers: "Workers",
                memory_mb: "Session budget (MB)",
                fairness_streak: "Consecutive batches per tenant",
                cache_entries: "Prediction cache limit",
                cache_ttl: "Cache lifetime (seconds)",
                ...(d.hardware.provider === "CUDA"
                  ? { gpu_slots: "Concurrent GPU batches" }
                  : {}),
              }).map(([k, v]) => (
                <label key={k}>
                  {v}
                  <input
                    required
                    name={k}
                    type="number"
                    step={k === "delay_ms" ? 0.1 : 1}
                    min={k === "delay_ms" || k.startsWith("cache_") ? 0 : 1}
                    defaultValue={c[k]}
                  />
                </label>
              ))}
            </div>
            <p>
              Smaller wait limits reduce queue time. The session budget bounds
              estimated memory for loaded models.
            </p>
            <Button disabled={busy}>Save settings</Button>
          </form>
        )}
        <div className="flow">
          {stages.map(([I, label, count]: any, i) => (
            <div key={label}>
              {i > 0 && <ArrowRight />}
              <I />
              <b>{count}</b>
              <small>{label}</small>
            </div>
          ))}
        </div>
        <Stats
          items={[
            ["Policy", policies[c.policy]],
            ["Max batch", c.batch],
            ["Wait limit", c.delay_ms + " ms"],
            ["Rejected", t.rejected || 0],
          ]}
        />
        {d.queues.map((q: Row) => (
          <p key={q.model}>
            {q.model} · {q.depth} waiting · oldest {fmt(q.oldest_ms)} ms
          </p>
        ))}
      </Panel>
      <div className="split">
        <Panel title="Dispatch history">
          <div className="scroll decisions">
            {d.decisions.map((r: Row) => (
              <button
                className={r.dispatch === selected?.dispatch ? "chosen" : ""}
                key={r.dispatch}
                onClick={() => pick(r)}
              >
                <strong>{r.model_id}</strong>
                <span>Batch {r.batch_size}</span>
                <code>{fmt(r.execution_ms, 4)} ms</code>
              </button>
            ))}
            {!selected && <Empty>Send requests to inspect a decision.</Empty>}
          </div>
        </Panel>
        <Panel title="Decision details">
          {selected ? (
            <>
              <p>
                {selected.reason} · {selected.source}
              </p>
              <Fields
                data={{
                  Model: selected.variant,
                  Selection: selected.preference,
                  Worker: selected.worker + " · " + selected.provider,
                  "Requested model": selected.requested_model,
                  "Feasible configurations": selected.feasible,
                  "Idle workers": selected.idle_workers,
                  "Validation accuracy":
                    selected.quality == null
                      ? "—"
                      : fmt(selected.quality * 100) + "%",
                  "Estimated execution": fmt(selected.predicted_ms, 5) + " ms",
                  "Actual execution": fmt(selected.execution_ms, 5) + " ms",
                  "Deadline slack": fmt(selected.slack_ms) + " ms",
                  "Estimated memory": bytes(selected.memory),
                }}
              />
            </>
          ) : (
            <Empty>Select a batch from the history.</Empty>
          )}
        </Panel>
      </div>
      <div className="split">
        <Panel title="Local workers">
          <p>
            {d.hardware.cpu} · {d.hardware.threads} thread(s) per session
          </p>
          {d.workers.map((w: Row) => (
            <div className="worker between" key={w.id}>
              <span className="row">
                <Server />
                {w.id}
              </span>
              <span>{w.provider}</span>
              <span className="badge ok">
                {w.active ? "Busy" : w.ready ? "Idle" : "Offline"}
              </span>
            </div>
          ))}
          {d.gpu && (
            <p>
              {d.gpu.name} detected · {d.gpu.util}% device use
            </p>
          )}
        </Panel>
        <Panel
          title="Batch distribution"
          action={<small>Last 300 batches</small>}
        >
          {Object.keys(d.batches).length ? (
            <Chart
              data={Object.entries(d.batches).map(([size, count]) => ({
                size,
                count,
              }))}
              x="size"
              series={["count"]}
              bars
              height={150}
            />
          ) : (
            <Empty>No completed batches yet.</Empty>
          )}
        </Panel>
      </div>
    </>
  );
}
