import defaultTheme from 'tailwindcss/defaultTheme';

/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  darkMode: 'class',
  theme: {
    extend: {
      // Nunito: rounded letter ends. Bundled with the app (@fontsource-variable/nunito), so it works offline.
      fontFamily: {
        sans: ['"Nunito Variable"', 'Nunito', ...defaultTheme.fontFamily.sans],
      },
    },
  },
  plugins: [],
}
