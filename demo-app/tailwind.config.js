/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["'Instrument Sans Variable'", "ui-sans-serif", "system-ui", "sans-serif"],
        display: ["'Bricolage Grotesque Variable'", "'Fraunces Variable'", "ui-serif", "serif"],
        serif: ["'Fraunces Variable'", "ui-serif", "Georgia", "serif"],
        comic: ["'Comic Neue'", "'Comic Sans MS'", "Arial", "sans-serif"],
        mono: ["'IBM Plex Mono'", "ui-monospace", "monospace"],
      },
      boxShadow: {
        panel: "4px 4px 0 #16151a",
        "panel-sm": "2px 2px 0 #16151a",
      },
      colors: {
        ink: { DEFAULT: "#16151a", soft: "#3b3944", mute: "#6d6a78" },
        paper: { DEFAULT: "#f7f1e3", deep: "#eee4d0" },
        fit: "#1a9e55",
        over: "#d7263d",
        miss: "#f08a24",
        accent: "#e4572e",
        teal: "#147d6f",
        gold: "#e4a41b",
        caption: "#ffe066",
      },
    },
  },
  plugins: [],
};
