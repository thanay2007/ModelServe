"use client";
import {
  QueryClient,
  QueryClientProvider,
  useQuery,
  useQueryClient,
} from "@tanstack/react-query";
import { createContext, useContext, useEffect, useState } from "react";
import { Check, X, TriangleAlert } from "lucide-react";
export type Row = Record<string, any>;
export type Model = Row & {
  id: string;
  task: string;
  shape: number[];
  version: number;
  architecture: string;
  active: boolean;
  labels: string[];
  precision: string;
  quality: number | null;
};
export const github = "https://github.com/thanay2007/ModelServe";
export const policies: Record<string, string> = {
  fifo: "Individual · FIFO",
  edf: "Earliest deadline",
  static: "Static batching",
  adaptive: "Adaptive batching",
  ml: "ML scheduling",
};
export const tasks: Record<string, string> = {
  image: "Image classification",
  text: "Text sentiment",
  tabular: "Tabular classification",
  regression: "Regression",
};
export function fmt(n?: number | null, d = 2) {
  return n == null
    ? "—"
    : n.toLocaleString("en-US", { maximumFractionDigits: d });
}
export function bytes(n: number) {
  return n > 1048576 ? fmt(n / 1048576, 1) + " MB" : fmt(n / 1024, 1) + " KB";
}
export function token() {
  return typeof window === "undefined" ? "" : sessionStorage.getItem("ms");
}
export function headers(): Record<string, string> {
  return token() ? { Authorization: "Bearer " + token() } : {};
}
export async function api<T = Row>(
  path: string,
  method = "GET",
  body?: unknown,
): Promise<T> {
  const form = body instanceof FormData;
  const res = await fetch("/api/v1/" + path, {
    method,
    headers: {
      ...headers(),
      ...(body && !form ? { "Content-Type": "application/json" } : {}),
    },
    body: form ? body : JSON.stringify(body),
    cache: "no-store",
  });
  const data = await res
    .json()
    .catch(() => ({ error: "API unavailable. Check the server connection." }));
  if (!res.ok || data.error) throw new Error(data.error || res.statusText);
  return data;
}
export function useData<T = Row>(path: string, interval?: number) {
  return useQuery({
    queryKey: [path],
    queryFn: () => api<T>(path),
    enabled: !!path,
    refetchInterval: interval,
    retry: false,
  });
}
const Notice = createContext<(s: string, bad?: boolean) => void>(() => {});
export function Providers({ children }: { children: React.ReactNode }) {
  const [client] = useState(() => new QueryClient());
  const [note, set] = useState<{ msg: string; bad?: boolean }>();
  useEffect(() => {
    if (note) {
      const timer = setTimeout(() => set(undefined), 4500);
      return () => clearTimeout(timer);
    }
  }, [note]);
  return (
    <QueryClientProvider client={client}>
      <Notice.Provider value={(msg, bad) => set({ msg, bad })}>
        {children}
        {note && (
          <div role="status" className="toast">
            {note.bad ? <TriangleAlert /> : <Check />}
            {note.msg}
            <button aria-label="Close message" onClick={() => set(undefined)}>
              <X />
            </button>
          </div>
        )}
      </Notice.Provider>
    </QueryClientProvider>
  );
}
export function useRun() {
  const [busy, set] = useState(false),
    notify = useContext(Notice),
    client = useQueryClient();
  async function run(callback: () => Promise<unknown>, message?: string) {
    set(true);
    try {
      await callback();
      if (message) {
        notify(message);
        await client.invalidateQueries();
      }
    } catch (e) {
      notify((e as Error).message, true);
    } finally {
      set(false);
    }
  }
  return { run, busy, notify };
}
export function useLive(active: boolean) {
  const [data, set] = useState<Row>(),
    [online, connect] = useState(false);
  useEffect(() => {
    if (!active) return;
    let last = Date.now(),
      stop = false,
      timer: ReturnType<typeof setTimeout>;
    const controller = new AbortController();
    async function start() {
      try {
        const first = await api("metrics");
        if (stop) return;
        set(first);
        connect(true);
        last = Date.now();
        const res = await fetch("/api/v1/events", {
          headers: headers(),
          signal: controller.signal,
        });
        if (!res.ok) throw Error();
        const reader = res
          .body!.pipeThrough(new TextDecoderStream())
          .getReader();
        let buf = "";
        while (!stop) {
          const { done, value } = await reader.read();
          if (done) break;
          buf += value;
          const chunks = buf.split("\n\n");
          buf = chunks.pop()!;
          for (const s of chunks) {
            if (!s.startsWith("data: ")) continue;
            const next = JSON.parse(s.slice(6));
            last = Date.now();
            connect(true);
            set((old) =>
              old && old.at > next.at
                ? old
                : {
                    ...next,
                    history: [
                      ...(old?.history || []).filter(
                        (r: Row) => r.at !== next.at,
                      ),
                      { ...next, logs: undefined, decisions: undefined },
                    ].slice(-900),
                  },
            );
          }
        }
      } catch {
        connect(false);
      }
      if (!stop) timer = setTimeout(start, 1500);
    }
    start();
    // Some proxies buffer event streams. Poll until fresh events resume.
    const watchdog = setInterval(async () => {
      if (Date.now() - last < 2800) return;
      try {
        const next = await api("metrics");
        if (!stop) {
          set(next);
          connect(true);
        }
      } catch {
        connect(false);
      }
    }, 2500);
    return () => {
      stop = true;
      controller.abort();
      clearTimeout(timer);
      clearInterval(watchdog);
    };
  }, [active]);
  return { data, online };
}
