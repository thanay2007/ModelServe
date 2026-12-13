"use client";
import { useState, useEffect } from "react";
import {
  LayoutDashboard,
  Box,
  SquareTerminal,
  Workflow,
  ChartColumn,
  BrainCircuit,
  KeyRound,
  BookOpen,
  Menu,
  Moon,
  Sun,
  Play,
  X,
  ArrowUpRight,
} from "lucide-react";
import { motion } from "framer-motion";
import { api, Model, useData, useLive, useRun, token } from "@/lib/api";
import { Brand, Empty } from "@/components/shared";
import { Button } from "@/components/ui/button";
import { Overview, Scheduler } from "@/features/monitor";
import { Models, Playground } from "@/features/models";
import { Benchmarks, Predictor } from "@/features/labs";
import { Keys, Guide } from "@/features/help";
const pages = [
  [
    "overview",
    "Overview",
    LayoutDashboard,
    "Monitor live inference traffic, server resources and individual requests.",
  ],
  [
    "models",
    "Models",
    Box,
    "Inspect trained models, manage versions and register compatible ONNX files.",
  ],
  [
    "playground",
    "Playground",
    SquareTerminal,
    "Send a real prediction request and inspect the output, timing and API code.",
  ],
  [
    "scheduler",
    "Scheduler",
    Workflow,
    "Follow requests from the queue to a worker and inspect each dispatch decision.",
  ],
  [
    "benchmarks",
    "Benchmarks",
    ChartColumn,
    "Compare scheduling policies on the same workload. Runs use a separate queue.",
  ],
  [
    "predictor",
    "Latency predictor",
    BrainCircuit,
    "See how accurately the engine estimates execution time before it runs a batch.",
  ],
  [
    "keys",
    "API keys",
    KeyRound,
    "Manage credentials for applications that call your prediction endpoints.",
  ],
  [
    "guide",
    "Documentation",
    BookOpen,
    "Learn how ModelServe handles predictions and connect your own application.",
  ],
] as const;
export default function Console() {
  const [page, go] = useState("overview"),
    [mobile, open] = useState(false),
    [dark, theme] = useState(false),
    [model, select] = useState("");
  const me = useData("auth/me"),
    who = me.data,
    { data, online } = useLive(!!who),
    { run, busy, notify } = useRun();
  const models = useData<Model[]>(who ? "models" : "", 15000).data || [];
  const admin = who?.role === "admin";
  const [, title, , description] = pages.find((p) => p[0] === page) ?? pages[0];
  useEffect(() => {
    const sync = () => {
      go(pages.find((p) => p[0] === location.hash.slice(1))?.[0] || "overview");
      open(false);
      window.scrollTo(0, 0);
    };
    sync();
    theme(localStorage.getItem("mode") === "dark");
    window.addEventListener("hashchange", sync);
    return () => window.removeEventListener("hashchange", sync);
  }, []);
  function nav(a: number, b: number) {
    return pages.slice(a, b).map(([id, label, I]) => (
      <a
        key={id}
        href={"#" + id}
        onClick={() => open(false)}
        className={id === page ? "selected" : ""}
      >
        <I />
        {label}
      </a>
    ));
  }
  function logout() {
    sessionStorage.removeItem("ms");
    location.reload();
  }
  return (
    <div
      className={"console " + (dark ? "dark " : "") + (mobile ? "opened" : "")}
    >
      {mobile && (
        <button
          className="backdrop"
          aria-label="Close navigation"
          onClick={() => open(false)}
        />
      )}
      <aside>
        <div className="row">
          <Brand />
          <button
            className="mobile"
            onClick={() => open(false)}
            aria-label="Close menu"
          >
            <X />
          </button>
        </div>
        <small>Workspace</small>
        {nav(0, 3)}
        <small>Performance</small>
        {nav(3, 6)}
        <div className="spacer" />
        {nav(who?.role === "guest" ? 7 : 6, 8)}
        <div className="environment">
          <span className="dot" />
          <div>
            <strong>
              {who?.mode === "demo"
                ? "Public demo"
                : who?.mode === "private"
                  ? "Private instance"
                  : "Local instance"}
            </strong>
            <small>{data?.hardware.provider ?? "—"} · ONNX Runtime</small>
          </div>
        </div>
      </aside>
      <div className="workspace">
        <header>
          <button
            className="mobile"
            aria-label="Open navigation"
            onClick={() => open(true)}
          >
            <Menu />
          </button>
          <span className="crumb">
            Console <span>/</span> <strong>{title}</strong>
          </span>
          <div className="row">
            <span className={"live " + (online ? "connected" : "")}>
              <i />
              {online ? "Live" : "Connecting"}
            </span>
            <button
              aria-label="Toggle theme"
              onClick={() => {
                localStorage.setItem("mode", dark ? "light" : "dark");
                theme(!dark);
              }}
            >
              {dark ? <Sun /> : <Moon />}
            </button>
            {who && token() && <button onClick={logout}>Sign out</button>}
          </div>
        </header>
        <motion.main
          key={page}
          initial={{ opacity: 0, y: 4 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.15 }}
        >
          <div className="heading">
            <div>
              <h1>{title}</h1>
              <p>{description}</p>
            </div>
            {who && ["overview", "scheduler"].includes(page) && (
              <Button
                disabled={busy}
                onClick={() =>
                  run(async () => {
                    const r = await api("demo", "POST");
                    notify(r.completed + " of 16 requests completed");
                  })
                }
              >
                <Play /> Send 16 requests
              </Button>
            )}
            {page === "guide" && (
              <Button asChild>
                <a href="/docs">
                  API reference
                  <ArrowUpRight />
                </a>
              </Button>
            )}
          </div>
          {me.error ? (
            <Login error={me.error.message} />
          ) : page === "guide" ? (
            <Guide />
          ) : !data || !who ? (
            <Empty>Waiting for the inference server…</Empty>
          ) : (
            <>
              {page === "overview" && <Overview data={data} models={models} />}
              {page === "models" && (
                <Models
                  models={models}
                  admin={admin}
                  play={(id) => {
                    select(id);
                    location.hash = "playground";
                  }}
                  data={data}
                />
              )}
              {page === "playground" && (
                <Playground
                  models={models.filter((m) => m.active)}
                  initial={model}
                />
              )}
              {page === "scheduler" && <Scheduler data={data} admin={admin} />}
              {page === "benchmarks" && (
                <Benchmarks models={models} admin={admin} />
              )}
              {page === "predictor" && (
                <Predictor models={models} admin={admin} />
              )}
              {page === "keys" && <Keys who={who} data={data} />}
            </>
          )}
        </motion.main>
      </div>
    </div>
  );
}
function Login({ error }: { error: string }) {
  const { run, busy } = useRun();
  if (!/key|Sign in/.test(error))
    return (
      <Empty>
        {error}
        <Button onClick={() => location.reload()}>Reconnect</Button>
      </Empty>
    );
  return (
    <form
      className="panel stack"
      onSubmit={(e) => {
        e.preventDefault();
        const body = Object.fromEntries(new FormData(e.currentTarget));
        run(async () => {
          const r = await api("auth/login", "POST", body);
          sessionStorage.setItem("ms", r.token);
          location.reload();
        });
      }}
    >
      <h2>Sign in to this instance</h2>
      <label>
        Email
        <input name="email" type="email" required />
      </label>
      <label>
        Password
        <input name="password" type="password" required />
      </label>
      <Button disabled={busy}>Sign in</Button>
    </form>
  );
}
