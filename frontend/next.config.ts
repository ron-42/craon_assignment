import type { NextConfig } from "next";

const config: NextConfig = { output: "standalone", transpilePackages: ["geist"] };
export default config;
