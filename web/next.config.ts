import type { NextConfig } from "next";

// A static export: Cloudflare Pages serves the files, and the browser talks to
// the API on Cloud Run directly. Cache Components and Partial Prefetching need
// a server at request time, so they are off.
const nextConfig: NextConfig = {
  output: "export",
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
