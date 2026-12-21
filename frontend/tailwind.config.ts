import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./app/**/*.{js,ts,jsx,tsx,mdx}",
    "./components/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        obsidian: "#0B0D12",
        slatecard: "#121620",
        goldaccent: "#D4AF37",
      },
    },
  },
  plugins: [],
};

export default config;
