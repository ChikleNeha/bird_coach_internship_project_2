/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      fontFamily: { sans: ['"Nunito"', '"DIN Round Pro"', '"Segoe UI"', "system-ui", "sans-serif"] },
      colors: {
        feather: { DEFAULT: "#58cc02", dark: "#58a700", light: "#d7ffb8" },
        macaw: { DEFAULT: "#1cb0f6", dark: "#1899d6", light: "#ddf4ff" },
        cardinal: { DEFAULT: "#ff4b4b", dark: "#ea2b2b", light: "#ffdfe0" },
        bee: { DEFAULT: "#ffc800", dark: "#e5b400" },
        snow: "#ffffff", polar: "#f7f7f7", swan: "#e5e5e5", hare: "#afafaf", wolf: "#777777", eel: "#4b4b4b",
      },
      boxShadow: {
        "btn-green": "0 4px 0 #58a700", "btn-blue": "0 4px 0 #1899d6", "btn-red": "0 4px 0 #ea2b2b",
        "btn-gray": "0 4px 0 #cecece", "btn-white": "0 2px 0 #e5e5e5", "btn-white-b": "0 4px 0 #e5e5e5",
      },
      keyframes: {
        pop: { "0%": { transform: "scale(.9)", opacity: 0 }, "100%": { transform: "scale(1)", opacity: 1 } },
        up: { "0%": { transform: "translateY(100%)" }, "100%": { transform: "translateY(0)" } },
        bob: { "0%,100%": { transform: "translateY(0)" }, "50%": { transform: "translateY(-6px)" } },
      },
      animation: { pop: "pop .2s ease-out", up: "up .25s ease-out", bob: "bob 2.4s ease-in-out infinite" },
    },
  },
  plugins: [],
};
