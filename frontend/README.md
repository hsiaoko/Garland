# Garland Frontend — Verifiable GraphRAG Q&A UI

A no-build static SPA (HTML/CSS/vanilla JS + [vis-network] via CDN) with four columns:

- **Chat** — classic Q&A. Each answer carries a confidence-cap badge
  (`reproducible / contributory / associative / insufficient`, with tooltip
  semantics), per-candidate status chips, and an "Inspect evidence &
  reasoning" entry point.
- **Reasoning Chain** — the AGQ pipeline as five explicit stages
  (Int → Plan → Ret → Ind⇄Ver → Syn): intent card (`trace.int`), plan goals,
  retrieved facts (`ret_facts`: graph triples + vector chunks, expandable),
  the candidate-rule DAG (`trace.rounds` or goals-based `trace.goals[].rounds`,
  edges from `parents`, colored by verification status, unknown nodes carry
  their `unknown_reason` inline, supported nodes carry their cap level), and
  the synthesized conclusions (`answer.conclusion`). Conclusions and DAG nodes
  cross-highlight: clicking a conclusion focuses its backing rule and loads
  its evidence.
- **Motif / Rule card** — one unified rule card per candidate, following the
  unified form `φ = ⟨Q, X→Y, op, V, cap⟩`: a topology slot (Q) and a
  dependency slot (X→Y), with renderers dispatched by the operator semantics:
  - *diagnostic / GAR* (`correlate`, …): pattern diagram `Q[x,y](X → Y)` +
    premise/consequent dependency + validity threshold +
    support/confidence/coverage bars;
  - *descriptive* (`lookup` / `compare` / `aggregate`): fully-bound evaluation
    path (`ticker @ year —[metric]→ value`, both endpoints constants) + the
    arithmetic that recomputes Y (`eval(X) = Y`);
  - *predictive* (`forecast`): history line chart with a dashed extrapolation
    to the predicted point + `f(history) → Y` summary and the backtest
    acceptance rule;
  - *prescriptive* (`prescribe`): ranked action list (treated vs control
    effect bars) + `do(A) ∧ X → ΔY` dependency.
- **Verification** (the V slot — what the verification oracle checked):
  KG instance subgraph for GARs (click an edge for its source chunk with
  `source_file` / `page_id` / `chunk_id` / `ticker` / `year` citation and
  `_premise_match` / `_target_match` audit flags); provenance quotes for
  descriptive rules; a replayable backtest-window table for forecasts;
  historical action/outcome samples for prescriptive rules. Scope toggle:
  *Selected rule* / *All supported*.
- **Graph Overview** (header button, slide-in drawer) — Neo4j
  `apoc.meta.stats`-style dataset profile: vertex/edge/triplet counts,
  relationship-type & entity-type distributions, property keys, tickers,
  year span, chunk count. Built offline by `scripts/build_graph_meta.py`
  → `outputs/graph_meta.json`.
- **Rule Library** (header button, slide-in drawer) — dataset-wide verified
  GARs (pattern + X→Y dependency + support/confidence/coverage). Shows a
  preview with a "View all" toggle. Served from `outputs/rules_library.json`
  if present, otherwise derived from the precomputed traces.

UI language toggles between English and 中文 (top-right button, persisted in
localStorage); only UI chrome is translated, data stays in English.

[vis-network]: https://visjs.github.io/vis-network/

## Run

From the repo root (recommended — sets the library paths the chunk
retriever's torchcodec import needs, and keeps pipeline logs in a file):

```bash
nohup bash frontend/run_server.sh > /tmp/garland_server.log 2>&1 &
# open http://localhost:8791/
```

Plain `uvicorn frontend.server:app --port 8791` also works, but without the
NVIDIA/FFmpeg library paths the live-query pipeline falls back to no vector
retriever (and may fail to load — see `run_server.sh` header). Always
redirect stdout to a file: the controller prints progress and dies with
BrokenPipeError on a closed pipe.

The stub server serves precomputed records from `outputs/agq_eval20.json`
(override with `GARLAND_DATA=/path/to/records.json`). Use the "Sample queries"
dropdown to load one and inspect its chain/evidence.

## API contract

| route | description |
|---|---|
| `GET /api/health` | liveness + record count |
| `GET /api/records` | summary list for the sample picker |
| `GET /api/records/{id}` | full record incl. `trace` |
| `GET /api/graph/meta` | dataset statistics from `outputs/graph_meta.json` (`GARLAND_META` to override) |
| `GET /api/rules` | dataset-wide GAR library: `outputs/rules_library.json` (`GARLAND_RULES`) or derived from traces |
| `POST /api/query` | `{question}` → full record, **live via the AGQ pipeline** |

`POST /api/query` loads the pipeline lazily on first call (CSR graph pickle
+ LLM client from `config/default.yaml` + metric store from
`outputs/indexes/metrics.parquet`), same wiring as `scripts/run_agq.py`.
First call is slow (graph load); each query then takes as long as the LLM
rounds take. Run the server with output redirected to a file
(`nohup ... > /tmp/garland_server.log 2>&1 &`) — the controller prints
progress to stdout and dies with BrokenPipeError if stdout is a closed pipe.

A record has the shape produced by `scripts/run_agq.py`:

```jsonc
{
  "id": 3, "question": "...", "answer_text": "...",
  "confidence": "associative", "statuses": ["supported", ...], "elapsed": 40.6,
  "trace": {
    "int":    {"analysis_type", "target", "objects", "tickers", "time_window", "constraints"},
    "plan":   [{"goal", "type"}],
    "rounds": [{"round": 1, "candidates": [RulePrimitive, ...]}],  // parents[] link the DAG
    "answer": {"analysis_type", "conclusion", "evidence", "process", "confidence"}
  }
}
```

## Wiring the real backend

The stub already calls the in-repo AGQ pipeline (see above). To use an
external backend instead, serve this folder from your own FastAPI app or set
`API_BASE` in `frontend/js/api.js` to your backend origin (CORS permitting);
keep the record shape produced by `scripts/run_agq.py`.

## Files

```
frontend/
├── index.html      four-column layout + header drawers
├── styles.css
├── js/
│   ├── i18n.js     EN/中文 UI strings + runtime toggle
│   ├── api.js      backend adapter (API_BASE, fetch wrappers)
│   ├── graph.js    evidence subgraph viewer (vis-network, GAR instances)
│   ├── chain.js    reasoning-chain DAG viewer (vis-network, hierarchical)
│   ├── overview.js graph-meta & rule-library drawers
│   └── app.js      orchestration: chat, state, panel wiring
└── server.py       FastAPI server (static + records/meta/rules API + live AGQ query)
```
