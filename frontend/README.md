# Enterprise Document Intelligence Frontend

React 19 + Vite + TypeScript + Tailwind CSS v4 SPA for grounded streaming RAG chat and async PDF document ingestion.

## Local Development

```bash
cd frontend
npm install
npm run dev
```

Vite proxies `/api/*` to `http://localhost:8000/*`. Configure optional defaults via `.env.local` (see `.env.example`).

## Scripts

- `npm run dev` — Start Vite dev server on `http://localhost:5173`
- `npm run typecheck` — Run `tsc --noEmit`
- `npm test` — Run Vitest SSE parser tests
- `npm run build` — Type-check and build production bundle into `dist/`
