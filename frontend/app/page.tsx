"use client";
import { useState } from "react";
import {
  ArrowRight,
  ArrowUpRight,
  Github as GithubIcon,
  Play,
  Timer,
  Layers3,
  Activity,
  Check,
  Copy,
} from "lucide-react";
import { Brand, Chart, External } from "@/components/shared";
import { Button } from "@/components/ui/button";
import { api, github, useRun, useData, fmt, Row, policies } from "@/lib/api";
import EngineArt from "@/components/engine-art";

const snippets = [
  { name: "Iris species", id: "iris", value: [5.1, 3.5, 1.4, 0.2] },
  {
    name: "Sentiment",
    id: "sentiment",
    value: "I loved this. It was fantastic!",
  },
  { name: "Regression", id: "linear", value: [0.1, 0.7, -0.4] },
];
export default function Home() {
  const [idx, pick] = useState(0),
    [out, result] = useState<Row>(),
    [count, batch] = useState(4),
    [copied, copy] = useState(false);
  const { run, busy } = useRun();
  const sample = snippets[idx],
    path = "models/" + sample.id + "/predict";
  const { data } = useData("benchmarks/reference");
  const rows = Object.keys(policies).map((p, i) => {
    const rr = data?.results?.filter((v: Row) => v.policy === p) || [];
    return {
      name: ["FIFO", "EDF", "Static", "Adaptive", "ML"][i],
      p95: rr.reduce((n: number, r: Row) => n + r.p95, 0) / rr.length,
    };
  });
  return (
    <main className="home">
      <header>
        <nav className="wrap">
          <Brand />
          <div className="navlinks">
            <a href="#engine">How it works</a>
            <a href="#benchmarks">Benchmarks</a>
            <a href="/console#guide">Documentation</a>
          </div>
          <div className="row">
            <a className="git" href={github}>
              <GithubIcon size={18} /> GitHub
            </a>
            <Button asChild>
              <a href="/console">
                Open console <ArrowUpRight />
              </a>
            </Button>
          </div>
        </nav>
      </header>
      <section className="hero">
        <div className="wrap hero-grid">
          <div className="herotext">
            <div className="eyebrow">
              <span /> Open-source inference engine
            </div>
            <h1>
              Serve ML models.
              <br />
              <em>Control latency.</em>
            </h1>
            <p>
              Turn ONNX models into prediction APIs. Batch requests, schedule
              them by deadline, and see exactly how your models perform under
              load.
            </p>
            <div className="row actions">
              <Button asChild size="lg">
                <a href="/console">
                  Explore console <ArrowRight />
                </a>
              </Button>
              <Button asChild variant="outline" size="lg">
                <a href="#try">
                  <Play /> Try inference
                </a>
              </Button>
            </div>
          </div>
          <div className="illustration">
            <EngineArt count={count} />
          </div>
        </div>
      </section>
      <section className="wrap quick" id="try">
        <div>
          <div className="eyebrow">Live playground</div>
          <h2>Make your first prediction</h2>
          <p>
            Pick an example and send it to a trained model. See the output and
            the time it took to serve it.
          </p>
          <div className="pills">
            {snippets.map((s, i) => (
              <button
                key={s.id}
                className={idx === i ? "picked" : ""}
                onClick={() => {
                  pick(i);
                  result(undefined);
                }}
              >
                {s.name}
              </button>
            ))}
          </div>
          <Button
            disabled={busy}
            onClick={() =>
              run(async () =>
                result(await api(path, "POST", { input: sample.value })),
              )
            }
          >
            <Play />
            {busy ? "Running…" : "Run prediction"}
          </Button>
        </div>
        <div className="terminal">
          <div>
            <span>
              <b>POST</b> /api/v1/{path}
            </span>
            <button
              aria-label="Copy request"
              onClick={async () => {
                await navigator.clipboard.writeText(
                  JSON.stringify({ input: sample.value }),
                );
                copy(true);
                setTimeout(() => copy(false), 1400);
              }}
            >
              {copied ? <Check /> : <Copy />}
            </button>
          </div>
          <pre>
            {"{\n  "}
            <span>"input"</span>
            {": "}
            <em>{JSON.stringify(sample.value)}</em>
            {"\n}"}
          </pre>
          <footer>
            {out ? (
              <>
                <b>
                  {out.prediction.scores?.[0].label ??
                    fmt(out.prediction.values[0], 4)}
                </b>
                <span>
                  {fmt(out.latency_ms)} ms · {out.provider} · Batch{" "}
                  {out.batch_size}
                </span>
              </>
            ) : (
              <span>Run the request to see your result here.</span>
            )}
          </footer>
        </div>
      </section>
      <section className="wrap explanation" id="engine">
        <div className="eyebrow">How it works</div>
        <h2>From request to response</h2>
        <div className="steps">
          {[
            [
              Layers3,
              "Group compatible inputs",
              "Requests for the same model, version and tensor shape can share an inference call.",
            ],
            [
              Timer,
              "Check the deadline",
              "The scheduler checks remaining time, memory and estimated execution cost before dispatch.",
            ],
            [
              Activity,
              "Return individual results",
              "The worker splits the output by row, then sends each prediction back to its caller.",
            ],
          ].map(([I, t, s]: any) => (
            <article key={t}>
              <I />
              <h3>{t}</h3>
              <p>{s}</p>
            </article>
          ))}
        </div>
        <div className="row simulator">
          <strong>Batching example</strong>
          <input
            type="range"
            min="1"
            max="4"
            value={count}
            aria-label="Example batch size"
            onChange={(e) => batch(+e.target.value)}
          />
          <span>
            16 compatible inputs ÷ {count} per batch → {Math.ceil(16 / count)}{" "}
            calls
          </span>
          <a className="link" href="/console#scheduler">
            See live scheduler <ArrowRight />
          </a>
        </div>
      </section>
      <section className="wrap quick" id="benchmarks">
        <div>
          <div className="eyebrow">Stored CPU experiment</div>
          <h2>What did batching change?</h2>
          <p>
            Compare p95 latency in milliseconds for the same digit classifier
            across three runs of 160 requests per second. Lower is faster.
          </p>
          <External href="/console#benchmarks">
            Inspect results and raw data
          </External>
        </div>
        {data ? (
          <Chart data={rows} x="name" series={["p95"]} bars />
        ) : (
          <p>Connect the API to see the stored results.</p>
        )}
      </section>
      <footer className="wrap row">
        <Brand />
        <External href={github}>GitHub</External>
        <External href="/docs">API reference</External>
      </footer>
    </main>
  );
}
