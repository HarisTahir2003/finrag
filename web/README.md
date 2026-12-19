# finrag web

The public demo's interface: a static Next.js site (`output: "export"`) that
talks to the finrag API (`finrag serve`) from the browser.

```bash
npm ci
NEXT_PUBLIC_API_URL=http://127.0.0.1:8000 npm run dev   # with `finrag serve` running
npm test                                                # the tick-and-tie matcher
npm run build                                           # static site in out/
```

Build-time settings:

| variable | what it is |
|---|---|
| `NEXT_PUBLIC_API_URL` | where the API is served; default `http://127.0.0.1:8000` |
| `NEXT_PUBLIC_TURNSTILE_SITE_KEY` | Cloudflare Turnstile site key; unset means no check. The API must then run without `TURNSTILE_SECRET_KEY`. Cloudflare's test key `1x00000000000000000000AA` always passes. |

The API only answers browsers from origins in `FINRAG_CORS_ORIGINS`
(default `http://localhost:3000`).

`data/eval.json` feeds the Evaluation page. `results/` is not committed, so
after an evaluation run regenerate it from the repository root with
`python scripts/export_eval.py`.

Pages: Ask (`app/page.tsx`), Search, Evaluation, About. `lib/tie.ts` decides
which figures in an answer agree with which passage or calculation, and
`lib/marks.ts` wraps them in the rendered markdown.
