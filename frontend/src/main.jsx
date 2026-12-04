import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import DemoApp from './demo/DemoApp.jsx'

createRoot(document.getElementById('root')).render(
  <StrictMode>
    <DemoApp />
  </StrictMode>,
)

// Service worker (installable PWA). Network-first: a rebuilt demo is never hidden behind a stale cache.
if ('serviceWorker' in navigator && import.meta.env.PROD) {
  window.addEventListener('load', () => {
    navigator.serviceWorker.register('/sw.js').catch((err) => {
      console.warn('SW registration failed:', err);
    });
  });
}
