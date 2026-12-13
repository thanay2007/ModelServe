import "@fontsource-variable/inter";
import "./style.css";
import { Providers } from "@/lib/api";
export const metadata = {
  title: "ModelServe · ML inference engine",
  description:
    "Run ONNX models, inspect the scheduler and compare latency under load.",
};
export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <Providers>{children}</Providers>
      </body>
    </html>
  );
}
