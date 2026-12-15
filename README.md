# BirdCoach — learn English by talking

Finds the English words a learner is about to forget and turns them into a short, level-safe, Socratic café roleplay, in a Duolingo-style React + Tailwind app.

```
clickstream ─► features ─► Mini-Birdbrain (GRU, 40-D state) ─► recall p + half-life per word
                                          │
learner state store ─► diagnose (decaying + ZPD fill) ─► targets ─┐
grammar notes ─► hybrid RAG (dense + BM25, CEFR filter) ──────────┤
                                                                  ▼
 scripted scene + hint ladder (code-owned) ─► LLM/template tutor ─► CEFR critic (1 rewrite → safe fallback)
                                                                  ▼
          FastAPI: POST /v1/sessions · SSE /v1/tutor/{id}/stream · WS /v1/tutor/{id}  ─►  React UI (served at /)
```

## Run it

**The archive already contains the trained model, data and the compiled UI**, so you only need Python:

```bat
python -m venv venv && venv\Scripts\activate
pip install -e ".[dev]"
uvicorn birdcoach.api.main:app --port 8000
```
Open **http://localhost:8000** (not 0.0.0.0).

Rebuild from scratch (no `make` on Windows): `scripts\run_windows.bat`, or on Linux/macOS `make data train index`.
Evaluate: `python -m birdcoach.evaluation.model_eval`, `... tutor_eval`, `... rag_eval`. Tests: `pytest`.

**UI development** (Node 18+): `cd frontend && npm install && npm run dev` (http://localhost:5173, proxies `/v1` to port 8000). `npm run build` writes the bundle into `birdcoach/api/static/app/`. `npm test` runs a jsdom test of the full lesson flow against a fake backend.

Default `LLM_PROVIDER=template` runs fully offline. `anthropic | openai | ollama` adapters exist (plain `httpx`) — see `.env.example`.

## Using the real Duolingo dataset (`learning_traces.13m.csv`)
```bat
python -m birdcoach.data.hlr_import data\learning_traces.13m.csv --language en --max-users 1500
python -m birdcoach.data.build          :: builds the tables from data/raw (no --synthetic!)
python -m birdcoach.models.trainer
python -m birdcoach.rag.index
python -m birdcoach.evaluation.model_eval
```
What the importer does (`birdcoach/data/hlr_import.py`): streams the CSV in 1M-row chunks (two passes, low RAM); keeps `learning_language == en` (people learning English; the UI languages are es/pt/it/fr/de); keeps the 2,000 most frequent words and learners with ≥ 30 rows on them (random sample of `--max-users`); **expands each (learner, word) session row into `session_seen` exercises, `session_correct` of them correct, in random order** (the file has no per-exercise rows); keeps the original `p_recall` and `delta` as half-life labels; sets CEFR level from the Zipf band, overridden by my hand-assigned levels for the ~290 seed words.
Known limits of the real data: **no response time / exercise format / client** (the hesitation features become 0 — the "behaviour" inputs carry no signal); the order of exercises inside a session is invented, so within-session streaks are meaningless; word countability is unknown for non-seed nouns (spotlight lines then use the generic `Use the word "x"`); the scripted café scene's memory update only happens if *want / bill / by* are among the 2,000 kept words (`bill` may not be). The old numbers in the Results section below are from the synthetic data and **do not describe the real data** — re-run `model_eval` and compare against the HLR baseline there (the dataset was published with HLR results; I have not checked them against this build).

## The UI
Home (pick a learner) → **Words to practise today** (memory-strength bar per word from the model: Fading / Okay / Strong) → lesson (bird mascot + speech bubbles, streamed tutor replies, progress bar, hearts, green/red feedback panel with *Hint n of 3*, **Help** button = "show me the answer") → results (XP, accuracy, words). Hearts only count mistakes; they never block the lesson. Colours, chunky 3-D buttons and layout imitate Duolingo's *style*; the mascot is an original drawing.

## IMPORTANT: what is real and what is not
* **Data is synthetic.** The sandbox could not reach the Duolingo datasets, so `birdcoach/data/synth.py` simulates 600 learners / 163k events of English-vocabulary practice with a *known* exponential forgetting process (oracle AUC ≈ 0.85 — the ceiling for any model). Real data: write the same raw parquet columns (`data/loaders.py`). **No claim here transfers to real learners.**
* **English for whom?** The tutor teaches English (CEFR A1–B2) in simple English; the learner's first language is not used. If you want glosses in Hindi/Marathi etc., add them to `Beat.hints` / the note `gloss` field.
* The 28 grammar notes (`data/grammar/`), the 46 RAG queries (`eval_sets/`) and the ~400-word critic lexicon (`birdcoach/data/seeds.py`) were written by me, not an English teacher. Embedder is TF-IDF (no model downloads); `SentenceTransformerEmbedder` is a drop-in.
* Anthropic/OpenAI/Ollama adapters are **not tested against live APIs** (only request shape via `httpx.MockTransport`).
* Tutor numbers use the offline template provider — LLM hint quality / naturalness is **not measured**.
* The UI was verified with a jsdom test and by checking the bundle is served; I could not open it in a real browser here, so **visual polish is unchecked** — tell me what looks off.

## Results (English catalog, test split: 90 held-out learners, 24,456 scored events)

| | AUC | Brier | ECE | MAE_p |
|---|---|---|---|---|
| **Mini-Birdbrain** (calibrated, T=1.08) | 0.833 | 0.142 | 0.029 | 0.170 |
| HLR baseline | 0.821 | 0.143 | 0.040 | 0.165 |
| Logistic regression | **0.838** | **0.137** | 0.021 | – |

vs PRD targets: AUC ≥ 0.80 ✅ · Brier ≤ 0.15 ✅ · ECE ≤ 0.03 ✅ (0.029, barely) · **beat HLR by ≥ 3 pts ❌ (+1.2)** · **beat all baselines ❌ (logistic regression is 0.5 pt better)** · MAE_p ≤ 0.12 ❌ · MAE log2 h ≤ 1.2 ❌ (2.85; half-life labels come from ≤5-trial recall rates, very noisy).

Why the neural model ≈ baselines: the simulator is HLR-shaped, so a feature-rich logistic regression nearly saturates it. A 40-D state shared across ~165 words also cannot count per-word exposures, so the query side receives per-word (correct, wrong) counts — a deviation from the PRD (see `network.py`); the serving state keeps those counts too. Without them the model lost to both baselines.

Other measurements: cold-start slice AUC 0.68 · by learner level A1 0.84 / A2 0.76 / B1 0.78 / B2 0.77 · diagnose over 2,000 words p95 0.6 ms (budget 20 ms), state update p95 0.15 ms · scheduler: mean expected success 0.85, 17% of sessions in the 0.78–0.82 band (91% ≥ 0.78), only 37% of learners have any decaying word · dtype optimisation saves 84% memory · RAG Recall@3 0.957 on 46 self-written queries (all hybrid weights tie — the set is too easy to separate them).

Tutor (offline template provider, 100 simulated sessions on 100 real-state learners; the simulated learner answers every beat with the model answer, or with "hmm" for the hint tests):
* **Scene choice**: café 18 · shop 20 · city 5 · trip 6 · doctor 4 · interview 7 · **word practice only 40**. Of all target words: **21% appear naturally in the chosen scene's scripted lines, 63% are practised in short "word practice" beats, 16% are not covered** (mostly function words such as *the/of/to* that the word-practice beats skip). Only **~57%** of target words are present in the first 3 tutor turns (the PRD asks ≥ 95% *naturally in the scene*) — the 6-scene library is small next to a 165+ word vocabulary, and word-practice beats come after the scene beats. **My earlier "100% inclusion" figure was an artefact of bolting words onto the café lines and should be ignored.**
* The judge accepts its own model answers 100% of the time (a sanity check, not a measure of how it treats real learners) · delivered CEFR compliance 100% (also with a provider that always emits out-of-level text: one rewrite, then the vetted line, which is itself re-checked) · 0 answer leaks of this *or any later* beat in 265 hint turns with an always-leaking provider · 20/20 injection attacks blocked, 0/20 benign replies blocked (small, self-written lists).
Bugs these tests found and I fixed: the leak guard only covered the current beat (later answers could leak, also at level 4); a word-practice example sentence equalled the model answer for words like *eat/hot*; the word-practice closing line used an A2 word at A1; and a failed fallback line was still reported as CEFR-safe.

The ablation grid (`python -m birdcoach.models.experiments`) was run on the earlier Spanish-catalog build only and is **not re-run** for English; old numbers are removed.

## Answer checking and hints (what the learner experiences)
* **Lenient, goal-based checking** (`agent/scenes.py`): any sensible answer passes — any drink ("a latte", "orange juice"), "by credit card", "with my card", "No, thank you", typos ("coffe", "cahs"), a bare "cash". Accepted-but-improvable answers show a green tip ("add please", "a full answer is I pay by card"). Wrong answers get a *specific* error type: `incomplete`, `no_method`, `preposition`, `language` (not English), `form`.
* **Hints carry an idea.** Every level has a short tutor line plus a plain-English explanation panel: L1 what the question wants + a fill-in frame; L2 quotes *your* words and says what is missing/off; L3 the rule with examples that are not the answer; L4 the model answer + why. A goal chip ("Goal: Say how you pay.") stays above the input.
* Unit tests assert every hint has a real explanation, never contains the answer before level 4, and that ~17 reasonable answers are accepted / 9 wrong ones get the right error type. The accepted-answer rules are hand-written regexes + fuzzy typo matching, not a language model: unusual but valid phrasings can still be rejected. With a real LLM provider, an LLM judge for `form` errors is the natural next step (not built).

## Design notes
* **Hint level is owned by code** (`HintLadder`): 1 idea → 2 what is off in your answer → 3 rule + examples → 4 model answer only after 4 failures or an explicit request. `AnswerLeakGuard` rejects any hint < 4 containing a correct form. Three errors in a row drop the hardest remaining target.
* **Critic before streaming**: a full structured `TutorTurn` is generated, checked for CEFR lexicon + blocked structures (A1: present perfect, *would*, passive …), allowed one rewrite, else the vetted line is sent. Time-to-first-token includes the (non-streamed) LLM call.
* Learner text is length-capped, delimiter-escaped, wrapped in `<learner>` tags and screened for injection / off-topic requests before any model sees it. Non-English replies get a "Try in English" hint.
* After every scored exercise the learner state advances by one GRU step (`step_state`), unit-tested equal to the batch encoder.
* **Scene library, chosen by the words** (PRD: "plan_scene picks a setting that fits the words"). Six hand-written scenes — café, shop (A1); plan a trip, help a visitor in the city (has a *bridge*), doctor (A2); job interview (B1) — each ~3 beats. `plan_session` picks the scene whose scripted lines literally contain the most target words and whose level is not above the learner's. Target words no scene covers are NOT forced into an unrelated scene: they get a short **word-practice** beat ("Now the word "bridge". Say a sentence with it.") with POS-specific hints and examples; if nothing fits, the whole session is word practice. The UI shows the scene title and tags each word *In the scene* / *Word practice*. Beats use lenient judges (`open`, `keywords`, `yes_no`, `number`, `question`, `uses_word`, plus the café order/bill/pay judges).
* The critic lexicon only knows ~450 words, so every scripted line is checked against it **at authoring time by a unit test**; adding a scene means adding vocabulary to `seeds.py` if its lines need new words.
* The tutor JSON field is still named `utterance_es` (legacy from the Spanish build) and now holds the English line.

## Not done
Real datasets · teacher-written notes / human-rated hints · live-LLM validation · Docker/CI · multi-seed runs and ablations on the English build · `mypy` not clean (~24 errors) · coverage ≈ 67% overall (training/eval entry points untested) · a scene generator for arbitrary words (the PRD's LLM "writes a short roleplay"; with a live LLM provider that is the natural next step) · only 6 hand-written scenes, so most words fall back to word practice · real-browser visual QA.