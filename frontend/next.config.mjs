const target = process.env.API_ORIGIN || "http://127.0.0.1:8000";
export default {
  outputFileTracingRoot: process.cwd(),
  devIndicators: false,
  compress: false,
  output: process.env.CONTAINER === "1" ? "standalone" : undefined,
  async rewrites() {
    return ["/api/:path*", "/docs", "/openapi.json"].map((source) => ({
      source,
      destination: target + source,
    }));
  },
};
