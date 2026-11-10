import type { NextConfig } from "next";

// Static export: `next build` writes plain HTML/CSS/JS to out/, served by a
// static host (Render static site). All data is fetched in the browser from
// NEXT_PUBLIC_API_URL.
const nextConfig: NextConfig = {
  output: "export",
  trailingSlash: true,
  images: { unoptimized: true },
  allowedDevOrigins: ["127.0.0.1", "localhost"],
};

export default nextConfig;
