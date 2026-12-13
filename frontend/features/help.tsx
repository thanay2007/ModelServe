import { useState } from "react";
import { Plus } from "lucide-react";
import { api, github, Row, useRun, useData } from "@/lib/api";
import { Panel, Fields, Empty, External } from "@/components/shared";
import { Button } from "@/components/ui/button";
export function Keys({ who, data }: { who: Row; data: Row }) {
  const { data: keys } = useData<Row[]>("api-keys"),
    models = useData<Row[]>("models").data || [],
    [scope, changeScope] = useState(""),
    [secret, set] = useState("");
  const { run, busy } = useRun();
  return (
    <>
      <Panel
        title="Access keys"
        action={
          who.role !== "guest" && (
            <Button
              disabled={busy}
              onClick={() =>
                run(
                  async () =>
                    set(
                      (
                        await api(
                          "api-keys" +
                            (scope
                              ? "?model=" + encodeURIComponent(scope)
                              : ""),
                          "POST",
                        )
                      ).token,
                    ),
                  "Key created",
                )
              }
            >
              <Plus />
              Create key
            </Button>
          )
        }
      >
        {who.role !== "guest" && (
          <label>
            New key permissions
            <select value={scope} onChange={(e) => changeScope(e.target.value)}>
              <option value="">Full account access</option>
              {models
                .filter((m) => m.active)
                .map((m) => (
                  <option key={m.id} value={m.id}>
                    Predict only · {m.id}
                  </option>
                ))}
            </select>
          </label>
        )}
        {secret && (
          <div className="inset stack">
            <strong>Copy this key now. It will only appear once.</strong>
            <code>{secret}</code>
            <Button onClick={() => set("")}>Dismiss</Button>
          </div>
        )}
        {!keys?.length ? (
          <Empty>
            {who.role === "guest"
              ? "Keys are disabled on the public demo."
              : "No active keys. Create a key to authenticate API requests."}
          </Empty>
        ) : (
          keys.map((k) => (
            <div className="worker between" key={k.id}>
              <code>{k.prefix}…</code>
              {k.model ? "Predict · " + k.model : "Full account"} · Expires{" "}
              {new Date(k.expires * 1000).toLocaleDateString()}
              <Button
                variant="danger"
                disabled={busy}
                onClick={() => {
                  if (confirm("Revoke this key?"))
                    run(async () => {
                      await api("api-keys/" + k.id, "DELETE");
                      set("");
                    }, "Key revoked");
                }}
              >
                Revoke
              </Button>
            </div>
          ))
        )}
      </Panel>
      <Panel title="Instance access">
        <Fields
          data={{
            Environment: who.mode,
            Role: who.role,
            "Queue quota": data.config.quota,
            "Requests per minute": who.role === "guest" ? 120 : 3000,
          }}
        />
        <pre className="code">Authorization: Bearer &lt;your-key&gt;</pre>
      </Panel>
    </>
  );
}
export function Guide() {
  return (
    <>
      <Panel title="Run a prediction">
        <p>
          Inference uses a trained model to compute an output from a new input.
          A serving engine keeps that model ready and accepts requests over
          HTTP.
        </p>
        <p>
          Open the{" "}
          <a className="link" href="#playground">
            Playground
          </a>
          , choose Iris MLP and run a prediction. The four numbers represent
          sepal length, sepal width, petal length and petal width in
          centimetres.
        </p>
        <pre className="code">{`curl -X POST http://localhost:8000/api/v1/models/iris/predict \\\n  -H 'Content-Type: application/json' \\\n  -d '{"input":[5.1,3.5,1.4,0.2],"budget_ms":100}'`}</pre>
        <p>
          Send a single example without the batch dimension. Include your bearer
          key on private instances. The digit models expect a tightly cropped
          digit on a contrasting background. Sentiment Lite is a small word-list
          demonstration and cannot interpret negation.
        </p>
      </Panel>
      <Panel title="Inside the engine">
        {[
          [
            "Models and versions",
            "Register single-input float32 ONNX graphs with a tabular or channel-first image tensor. The server checks the graph, warms it and runs a numerical batching check. A new version becomes the default while prior versions remain addressable.",
          ],
          [
            "Queue and dispatch",
            "Each request has a time budget. Individual FIFO processes requests in order. Earliest deadline first favors urgent calls. Static batching waits for a group or a time limit. Adaptive policies can dispatch early to leave time for execution.",
          ],
          [
            "ML scheduling",
            "A fitted regressor estimates execution time. The scheduler compares compatible batch sizes using estimated throughput, memory and remaining time. Unseen configurations use measured history or a warm-up estimate.",
          ],
          [
            "Quality constraints",
            "The digit variants share a label map and a held-out dataset. A minimum accuracy filters eligible variants. Validation accuracy measures past performance across many examples.",
          ],
          [
            "Reading the graphs",
            "Throughput counts completed predictions per second. Goodput only includes those served on time. p95 is the latency at or below which 95% of observed responses completed. Always check rejections and timeouts alongside it.",
          ],
          [
            "Reproducing results",
            "Benchmarks replay scheduled arrivals using the same inputs for each policy. Cold runs skip warm-up. The load generator records issue lag separately. Traffic here stays outside the live serving queue.",
          ],
          [
            "Deployment",
            "Run docker compose up --build in the repository. Keep local mode on loopback. Use demo mode for a restricted public console and private mode with bearer keys for an authenticated instance.",
          ],
        ].map(([title, text]) => (
          <article key={title}>
            <h3>{title}</h3>
            <p>{text}</p>
          </article>
        ))}
        <div className="row wraprow">
          <External href={github}>Source & setup</External>
          <External href={github + "/blob/thanay/docs/research.md"}>
            Research notes
          </External>
          <External href="/docs">OpenAPI</External>
        </div>
      </Panel>
    </>
  );
}
