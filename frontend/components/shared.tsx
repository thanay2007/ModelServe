import {
  Activity,
  ArrowUpRight,
  Box,
  ChartNoAxesCombined,
  ImageIcon,
  MessageSquareText,
  Table2,
} from "lucide-react";
import { Model, Row, fmt } from "@/lib/api";
import {
  AreaChart,
  Area,
  ResponsiveContainer,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
  BarChart,
  Bar,
} from "recharts";
export function Brand() {
  return (
    <a href="/" className="brand">
      <svg viewBox="0 0 40 40" width="34" height="34" aria-hidden>
        <path fill="#335efa" d="M20 2 39 12 20 22 1 12Z" />
        <path fill="#1833ac" d="m1 20 5-3 14 8 14-8 5 3-19 11Z" />
        <path fill="#25c4e6" d="m1 28 5-3 14 9 14-9 5 3-19 11Z" />
      </svg>
      ModelServe
    </a>
  );
}
export function Icon({ task }: { task: string }) {
  const I =
    (
      {
        image: ImageIcon,
        text: MessageSquareText,
        tabular: Table2,
        regression: ChartNoAxesCombined,
      } as Record<string, typeof Activity>
    )[task] || Box;
  return (
    <span className={"tile " + task}>
      <I />
    </span>
  );
}
export function ModelName({ m }: { m: Model }) {
  return (
    <div className="row">
      <Icon task={m.task} />
      <div>
        <strong>{m.architecture}</strong>
        <small>
          {m.id} · v{m.version}
        </small>
      </div>
    </div>
  );
}
export function Status({ active }: { active: boolean }) {
  return (
    <span className={active ? "badge ok" : "badge"}>
      <i />
      {active ? "Active" : "Inactive"}
    </span>
  );
}
export function Panel({
  title,
  action,
  children,
  className = "",
}: {
  title?: string;
  action?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <section className={"panel " + className}>
      {title && (
        <div className="panelhead">
          <h2>{title}</h2>
          {action}
        </div>
      )}
      {children}
    </section>
  );
}
export function Stats({ items }: { items: [string, React.ReactNode][] }) {
  return (
    <div className="stats">
      {items.map(([k, v]) => (
        <div key={k}>
          <small>{k}</small>
          <b>{v}</b>
        </div>
      ))}
    </div>
  );
}
export function Fields({ data }: { data: Row }) {
  return (
    <dl>
      {Object.entries(data).map(([k, v]) => (
        <div key={k}>
          <dt>{k}</dt>
          <dd>{v ?? "—"}</dd>
        </div>
      ))}
    </dl>
  );
}
export function Empty({ children }: { children: React.ReactNode }) {
  return (
    <div className="empty">
      <Activity />
      {children}
    </div>
  );
}
export function External({
  href,
  children,
}: {
  href: string;
  children: React.ReactNode;
}) {
  return (
    <a className="link" href={href} target="_blank" rel="noreferrer">
      {children}
      <ArrowUpRight size={15} />
    </a>
  );
}
export function Chart({
  data,
  x,
  series,
  bars = false,
  height = 215,
}: {
  data: Row[];
  x: string;
  series: string[];
  bars?: boolean;
  height?: number;
}) {
  const colors = ["#3662ff", "#10baa3", "#ae67f8"];
  const C = bars ? BarChart : AreaChart;
  return (
    <div className="chart" style={{ height }}>
      <ResponsiveContainer width="100%" height="100%" minWidth={1}>
        <C data={data} margin={{ left: 0, right: 18, bottom: 0, top: 8 }}>
          <defs>
            {series.map((s, i) => (
              <linearGradient
                key={s}
                id={"shade" + s}
                x1="0"
                y1="0"
                x2="0"
                y2="1"
              >
                <stop stopColor={colors[i]} stopOpacity=".2" />
                <stop offset="100%" stopColor={colors[i]} stopOpacity="0" />
              </linearGradient>
            ))}
          </defs>
          <CartesianGrid
            vertical={false}
            stroke="var(--line)"
            strokeDasharray="3 4"
          />
          <XAxis
            dataKey={x}
            tickLine={false}
            axisLine={false}
            minTickGap={18}
            tick={{ fontSize: 11, fill: "var(--muted)" }}
          />
          <YAxis
            width={52}
            axisLine={false}
            tickLine={false}
            tick={{ fontSize: 11, fill: "var(--muted)" }}
            tickFormatter={(v) => fmt(v, 3)}
          />
          <Tooltip
            contentStyle={{
              background: "var(--card)",
              border: "1px solid var(--line)",
              borderRadius: 10,
              fontSize: 12,
            }}
            formatter={(v) => fmt(Number(v), 5)}
          />
          {series.map((s, i) =>
            bars ? (
              <Bar
                key={s}
                dataKey={s}
                fill={colors[i]}
                radius={[5, 5, 0, 0]}
                isAnimationActive={false}
              />
            ) : (
              <Area
                key={s}
                dataKey={s}
                stroke={colors[i]}
                strokeWidth={2.3}
                fill={"url(#shade" + s + ")"}
                isAnimationActive={false}
                type="linear"
                dot={
                  s.startsWith("p")
                    ? { r: 2, strokeWidth: 0, fill: colors[i] }
                    : false
                }
              />
            ),
          )}
        </C>
      </ResponsiveContainer>
    </div>
  );
}
