/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  darkMode: 'class',
  theme: {
    extend: {
      colors: {
        background: '#080B10',
        surface: {
          DEFAULT: '#101319',
          dim: '#080B10',
          lowest: '#0B0E13',
          low: '#161D2E',
          container: '#1D2436',
          high: '#273147',
          highest: '#323D57',
        },
        primary: {
          DEFAULT: '#00D2FF',
          container: '#00566A',
          glow: 'rgba(0, 210, 255, 0.25)',
        },
        secondary: {
          DEFAULT: '#8B5CF6',
          container: '#5516BE',
          glow: 'rgba(139, 92, 246, 0.25)',
        },
        clinical: {
          error: '#FF3B5C',
          warning: '#FFB020',
          success: '#00E599',
          outline: '#28344D',
        },
      },
      fontFamily: {
        sans: ['Inter', 'sans-serif'],
        mono: ['JetBrains Mono', 'monospace'],
      },
      boxShadow: {
        'hud': '0 0 20px -5px rgba(0, 210, 255, 0.15)',
        'hud-purple': '0 0 20px -5px rgba(139, 92, 246, 0.2)',
        'hud-red': '0 0 25px -5px rgba(255, 59, 92, 0.3)',
      },
    },
  },
  plugins: [],
};
