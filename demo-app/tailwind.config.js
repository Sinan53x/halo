/** @type {import('tailwindcss').Config} */
export default {
  future: { hoverOnlyWhenSupported: true },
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
        ink: { DEFAULT: "#16151a", soft: "#3b3944", mute: "#5c5966" },
        paper: { DEFAULT: "#f7f1e3", deep: "#eee4d0" },
        fit: { DEFAULT: "#1a9e55", ink: "#12753e" },
        over: { DEFAULT: "#d7263d", ink: "#a3122a" },
        miss: { DEFAULT: "#f08a24", ink: "#a85608" },
        accent: { DEFAULT: "#e4572e", ink: "#bf3d18" },
        teal: { DEFAULT: "#147d6f", ink: "#0d5f54" },
        gold: { DEFAULT: "#e4a41b", ink: "#8f6100" },
        caption: "#ffe066",
      },
    },
  },
  plugins: [],
};
