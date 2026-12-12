// Cloudflare deployment: an assets-only Worker serving dist/site at v60.pinroj.com.
// Deploy with `npm run deploy`.
import { defineConfig } from 'cf/config';

export default defineConfig({
  worker: {
    name: 'pourover-sim',
    compatibilityDate: '2026-12-13',
    domains: ['v60.pinroj.com'],
  },
});
