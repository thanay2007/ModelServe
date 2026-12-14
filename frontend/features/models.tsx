import { useEffect, useState } from "react";
import {
  ArrowRight,
  Play,
  Plus,
  Upload,
  X,
  Copy,
  RotateCcw,
} from "lucide-react";
import {
  api,
  fmt,
  bytes,
  Model,
  Row,
  tasks,
  useRun,
  useData,
  policies,
} from "@/lib/api";
import {
  Panel,
  Fields,
  ModelName,
  Status,
  Empty,
  Chart,
} from "@/components/shared";
import { Button } from "@/components/ui/button";

export function Models({
  models,
  admin,
  play,
  data,
}: {
  models: Model[];
  admin: boolean;
  play: (s: string) => void;
  data: Row;
}) {
  const [id, inspect] = useState(""),
    [form, upload] = useState(false);
  const m = models.find((m) => m.id === id);
  const { run, busy } = useRun();
  const versions = useData<Model[]>(
    id ? "models/" + id + "/versions" : "",
  ).data;
  const profiles = useData<Row[]>(
    id ? "models/" + id + "/profiles" : "",
    3000,
  ).data;
  const profile = profiles?.at(-1);
  const events = useData<Row[]>(
    admin && id ? "models/" + id + "/events" : "",
    3000,
  ).data;
  const [metric, plot] = useState("mean");
  function action(path: string, method = "POST") {
    run(async () => {
      await api("models/" + id + path, method);
      if (method === "DELETE") inspect("");
    }, "Registry updated");
  }
  return (
    <>
      <Panel
        title={"Registered models · " + models.length}
        action={
          admin && (
            <Button
              onClick={() => {
                inspect("");
                upload(true);
              }}
            >
              <Plus />
              Register model
            </Button>
          )
        }
      >
        {form && (
          <form
            className="inset stack"
            onSubmit={(e) => {
              e.preventDefault();
              const payload = new FormData(e.currentTarget);
              run(async () => {
                const v = await api(
                  id ? "models/" + id + "/versions" : "models",
                  "POST",
                  payload,
                );
                inspect(v.id);
                upload(false);
              }, "Model validated and activated");
            }}
          >
            <div className="between">
              <h3>{id ? "New version of " + id : "Register an ONNX model"}</h3>
              <button
                type="button"
                aria-label="Close"
                onClick={() => upload(false)}
              >
                <X />
              </button>
            </div>
            <p>
              Use a single float32 input and output, with a dynamic batch axis
              or a fixed batch of one. Only upload trusted files up to 16 MiB.
            </p>
            {!id && (
              <label>
                Model ID
                <input
                  name="name"
                  placeholder="my-classifier"
                  required
                  pattern="[a-z][a-z0-9\-]{1,39}"
                />
              </label>
            )}
            <label>
              ONNX artifact
              <input type="file" name="file" required accept=".onnx" />
            </label>
            <label>
              Task
              <select name="task" defaultValue={m?.task}>
                <option value="tabular">Tabular classification</option>
                <option value="image">Image classification</option>
                <option value="regression">Regression</option>
              </select>
            </label>
            <label>
              Class labels for logits (optional)
              <input
                name="labels"
                placeholder="cat, dog"
                defaultValue={m?.labels.join(", ")}
              />
            </label>
            <Button disabled={busy}>
              <Upload />
              {busy ? "Validating…" : "Validate and activate"}
            </Button>
          </form>
        )}
        <div className="scroll">
          <table>
            <thead>
              <tr>
                {["Model", "Task", "Precision", "Size", "Status", ""].map(
                  (k) => (
                    <th key={k}>{k}</th>
                  ),
                )}
              </tr>
            </thead>
            <tbody>
              {models.map((v) => (
                <tr key={v.id}>
                  <td>
                    <button
                      onClick={() => {
                        inspect(v.id);
                        upload(false);
                      }}
                    >
                      <ModelName m={v} />
                    </button>
                  </td>
                  <td>{tasks[v.task]}</td>
                  <td>{v.precision}</td>
                  <td>{bytes(v.size)}</td>
                  <td>
                    <Status active={v.active} />
                  </td>
                  <td>
                    <button
                      className="link"
                      onClick={() => {
                        inspect(v.id);
                        upload(false);
                      }}
                    >
                      Inspect <ArrowRight size={14} />
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
      {m && !form && (
        <Panel
          title={m.architecture + " · v" + m.version}
          action={
            <button aria-label="Close details" onClick={() => inspect("")}>
              <X />
            </button>
          }
        >
          <div className="row wraprow">
            {m.active && (
              <Button onClick={() => play(m.id)}>
                <Play />
                Try model
              </Button>
            )}
            {admin && (
              <>
                <Button
                  variant="outline"
                  onClick={() => action(m.active ? "/deactivate" : "/activate")}
                >
                  {m.active ? "Deactivate" : "Activate"}
                </Button>
                <Button variant="outline" onClick={() => action("/profile")}>
                  Profile model
                </Button>
                {m.active && (
                  <Button variant="outline" onClick={() => action("/warm")}>
                    Warm up
                  </Button>
                )}
                {!m.trusted && (
                  <>
                    <Button
                      variant="outline"
                      onClick={() => {
                        upload(true);
                        window.scrollTo(0, 0);
                      }}
                    >
                      New version
                    </Button>
                    {m.version > 1 && (
                      <Button
                        variant="outline"
                        onClick={() => action("/rollback")}
                      >
                        Roll back
                      </Button>
                    )}
                    <Button
                      variant="danger"
                      onClick={() => {
                        if (confirm("Delete all versions of " + id + "?"))
                          action("", "DELETE");
                      }}
                    >
                      Delete
                    </Button>
                  </>
                )}
              </>
            )}
          </div>
          <div className="split">
            <Fields
              data={{
                Input: m.input + " · [" + m.shape.join(", ") + "]",
                Output: m.output + " · [" + m.outputs + "]",
                "Data type": m.dtype,
                "Batch limit": m.max_batch,
                Provider: m.provider,
                Resident: data.loaded.some((key: string) =>
                  key.endsWith(m.checksum),
                )
                  ? "Yes"
                  : "No",
              }}
            />
            <Fields
              data={{
                "Validation set": m.dataset,
                Samples: m.validation_size,
                Accuracy: m.quality == null ? "—" : fmt(m.quality * 100) + "%",
                "Mean absolute error": fmt(m.mae, 4),
                "Load time": fmt(m.load_ms) + " ms",
                "Warm-up": fmt(m.warm_ms) + " ms",
              }}
            />
          </div>
          <p className="mono">SHA-256 · {m.checksum}</p>
          <p className="mono">POST {m.predict_path}</p>
          {!!events?.length && (
            <details>
              <summary>Lifecycle history</summary>
              {events.slice(0, 20).map((event) => (
                <p key={event.id}>
                  {new Date(event.at * 1000).toLocaleString()} · v
                  {event.version} · {event.state}
                </p>
              ))}
            </details>
          )}
          {versions && versions.length > 1 && (
            <div className="row wraprow">
              {versions.map((v) => (
                <Button
                  disabled={!admin || v.active}
                  key={v.version}
                  variant="outline"
                  onClick={() => action("/activate?version=" + v.version)}
                >
                  v{v.version} {v.active ? "active" : "· activate"}
                </Button>
              ))}
            </div>
          )}
          {profile && (
            <>
              <div className="between">
                <h3>Batch profile · {profile.status}</h3>
                <select
                  aria-label="Metric"
                  value={metric}
                  onChange={(e) => plot(e.target.value)}
                >
                  <option value="mean">Mean latency (ms)</option>
                  <option value="throughput">Throughput /s</option>
                  <option value="rss">Process RSS (bytes)</option>
                </select>
              </div>
              <Chart x="batch" data={profile.results} series={[metric]} bars />
            </>
          )}
        </Panel>
      )}
    </>
  );
}

export function Playground({
  models,
  initial,
}: {
  models: Model[];
  initial: string;
}) {
  const [id, choose] = useState(initial);
  const m = models.find((m) => m.id === id) || models[0];
  return m ? (
    <PlayForm key={m.id} m={m} models={models} choose={choose} />
  ) : (
    <Empty>Activate a model in the registry to get started.</Empty>
  );
}
function PlayForm({
  models,
  m,
  choose,
}: {
  models: Model[];
  m: Model;
  choose: (s: string) => void;
}) {
  const sample =
    m.sample ?? (m.task === "image" ? null : Array(m.shape[0]).fill(0));
  const [value, set] = useState(
      typeof sample === "string" ? sample : JSON.stringify(sample),
    ),
    [image, preview] = useState(""),
    [budget, time] = useState(m.trusted && m.size < 5000000 ? 500 : 5000),
    [preference, pref] = useState("explicit"),
    [min, quality] = useState(""),
    [out, result] = useState<Row>(),
    [lang, code] = useState("curl");
  const { run, busy } = useRun();
  const [origin, host] = useState("");
  useEffect(() => host(location.origin), []);
  let input;
  try {
    input = image || (m.task === "text" ? value : JSON.parse(value));
  } catch {
    input = undefined;
  }
  const body = {
    input,
    budget_ms: budget,
    preference,
    ...(min ? { minimum_quality: +min / 100 } : {}),
  };
  const url = origin + "/api/v1/models/" + m.id + "/predict";
  const payload = JSON.stringify(body),
    safe = payload.replaceAll("'", "'\\''");
  const snippet =
    lang === "curl"
      ? `curl -X POST '${url}' \\\n  -H 'Content-Type: application/json' \\\n  -d '${safe}'`
      : lang === "Python"
        ? `import httpx\n\nresponse = httpx.post("${url}", json=${payload})\nprint(response.json())`
        : `const response = await fetch("${url}", {\n  method: "POST",\n  headers: {"Content-Type": "application/json"},\n  body: JSON.stringify(${payload})\n})\nconsole.log(await response.json())`;
  return (
    <>
      <div className="split">
        <Panel title="Request">
          <form
            className="stack"
            onSubmit={(e) => {
              e.preventDefault();
              run(async () => {
                result(undefined);
                if (input == null)
                  throw Error("Enter valid input or select an image");
                result(await api("models/" + m.id + "/predict", "POST", body));
              });
            }}
          >
            <label>
              Model
              <select value={m.id} onChange={(e) => choose(e.target.value)}>
                {models.map((v) => (
                  <option key={v.id} value={v.id}>
                    {v.architecture} · {v.precision} · {v.id}
                  </option>
                ))}
              </select>
            </label>
            {m.task === "image" ? (
              <>
                <div className="imagebox">
                  {image ? (
                    <img alt="Your image" src={image} />
                  ) : sample ? (
                    <div className="digit">
                      {sample[0].flat().map((x: number, i: number) => (
                        <i key={i} style={{ opacity: x }} />
                      ))}
                    </div>
                  ) : (
                    <Upload />
                  )}
                  <span>
                    {m.group === "digits"
                      ? "Upload one centered handwritten digit"
                      : "Choose an image"}
                  </span>
                  <input
                    type="file"
                    aria-label="Image"
                    accept="image/png,image/jpeg,image/webp"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) {
                        const reader = new FileReader();
                        reader.onload = () => preview(String(reader.result));
                        reader.readAsDataURL(f);
                      }
                    }}
                  />
                </div>
              </>
            ) : (
              <label>
                {m.task === "text"
                  ? "Review text"
                  : "Input tensor · [" + m.shape.join(", ") + "]"}
                <textarea
                  rows={4}
                  value={value}
                  onChange={(e) => set(e.target.value)}
                />
              </label>
            )}
            {m.group && (
              <div className="formgrid">
                <label>
                  Variant
                  <select
                    value={preference}
                    onChange={(e) => pref(e.target.value)}
                  >
                    <option value="explicit">Selected model</option>
                    <option value="fastest">Lowest estimated latency</option>
                    <option value="quality">Highest accuracy</option>
                    <option value="smallest">Smallest file</option>
                  </select>
                </label>
                <label>
                  Min. accuracy (%)
                  <input
                    type="number"
                    min={0}
                    max={100}
                    step=".01"
                    value={min}
                    placeholder="Optional"
                    onChange={(e) => quality(e.target.value)}
                  />
                </label>
              </div>
            )}
            <label>
              Latency budget (ms)
              <input
                type="number"
                value={budget}
                min={1}
                max={10000}
                onChange={(e) => time(+e.target.value)}
              />
            </label>
            <div className="row">
              <Button disabled={busy}>
                <Play />
                Run prediction
              </Button>
              <Button
                variant="ghost"
                type="reset"
                onClick={() => {
                  set(
                    typeof sample === "string"
                      ? sample
                      : JSON.stringify(sample),
                  );
                  preview("");
                  result(undefined);
                  time(m.trusted && m.size < 5000000 ? 500 : 5000);
                  quality("");
                  pref("explicit");
                }}
              >
                <RotateCcw />
                Reset
              </Button>
            </div>
          </form>
        </Panel>
        <Panel
          title="Prediction"
          action={out && <span className="badge ok">Completed</span>}
        >
          {!out ? (
            <Empty>Run a prediction to see output and execution details.</Empty>
          ) : (
            <>
              {out.prediction.scores ? (
                <>
                  {out.prediction.scores.map((s: Row) => (
                    <div key={s.label} className="score">
                      <strong>{s.label}</strong>
                      <div>
                        <div style={{ width: s.score * 100 + "%" }} />
                      </div>
                      {fmt(s.score * 100)}%
                    </div>
                  ))}
                  <p>Softmax scores are uncalibrated.</p>
                </>
              ) : (
                <pre>{JSON.stringify(out.prediction.values)}</pre>
              )}
              <Fields
                data={{
                  Model: out.model_id + " · v" + out.version,
                  Variant: out.variant,
                  Execution: out.worker + " · " + out.provider,
                  Scheduling: policies[out.policy],
                  "Batch size": out.batch_size,
                  Queue: fmt(out.queue_ms, 4) + " ms",
                  Inference: fmt(out.execution_ms, 5) + " ms",
                  "Server total": fmt(out.latency_ms, 3) + " ms",
                }}
              />
            </>
          )}
        </Panel>
      </div>
      <Panel
        title="API example"
        action={
          <div className="row">
            <select
              value={lang}
              aria-label="Language"
              onChange={(e) => code(e.target.value)}
            >
              {["curl", "Python", "JavaScript"].map((k) => (
                <option key={k}>{k}</option>
              ))}
            </select>
            <Button
              variant="outline"
              size="sm"
              onClick={() =>
                run(
                  () => navigator.clipboard.writeText(snippet),
                  "Example copied",
                )
              }
            >
              <Copy />
              Copy
            </Button>
          </div>
        }
      >
        <pre className="code">{snippet}</pre>
        <p>
          Private instances require an Authorization header with your bearer
          key.
        </p>
      </Panel>
    </>
  );
}
