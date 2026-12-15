# BirdCoach: learn English by talking

BirdCoach finds the English words a learner is about to forget and turns them into a short, level safe, Socratic roleplay, in a Duolingo style React and Tailwind app.

```
clickstream ─► features ─► Mini Birdbrain (GRU, 40 number state) ─► recall p + half life per word
                                          │
learner state store ─► diagnose (decaying words + comfort fill) ─► targets ─┐
grammar notes ─► hybrid RAG (dense + BM25, CEFR filter) ────────────────────┤
                                                                            ▼
 scene library + word practice + hint ladder (code owned) ─► LLM or template tutor ─► CEFR critic
                                                                            ▼
          FastAPI: POST /v1/sessions, SSE /v1/tutor/{id}/stream, WS /v1/tutor/{id}  ─►  React UI (served at /)
```

## Run it

The package already contains a trained model, the compiled UI and the RAG index, so you only need Python.

```bat
python -m venv venv
venv\Scripts\activate
pip install -e ".[dev]"
uvicorn birdcoach.api.main:app --port 8000
```

Open http://localhost:8000 (not 0.0.0.0). Windows has no `make`; `scripts\run_windows.bat` runs the rebuild steps. Tests: `pytest`. UI development (Node 18 or newer): `cd frontend`, `npm install`, `npm run dev`; `npm run build` writes the bundle into `birdcoach/api/static/app/`.

The default `LLM_PROVIDER=template` runs fully offline. Adapters for `anthropic`, `openai` and `ollama` exist (plain `httpx`, see `.env.example`).

## Training on the real Duolingo dataset (what I ran)

```bat
python -m birdcoach.data.hlr_import data\learning_traces.13m.csv --language en --max-users 1500
python -m birdcoach.data.build
python -m birdcoach.models.trainer
python -m birdcoach.rag.index
python -m birdcoach.evaluation.model_eval
```

The importer streams the 1.31 GB CSV in chunks, keeps `learning_language == en`, keeps the 2,000 most frequent words, samples learners with at least 30 rows, and **expands each (learner, word) session row into individual exercises** (`session_correct` of `session_seen` are marked correct, in random order, because the file has no per exercise rows). The original `p_recall` and `delta` are kept as half life labels. The file has no response time, exercise format or client, so the hesitation features are zero.

### Results on the real data

| Item | Value |
|---|---|
| Session rows used | 324,249 |
| Expanded exercise events | 574,158 (574,153 after cleaning) |
| Learners | 1,500 |
| Words in the catalog | 1,998 |
| Overall accuracy (base rate) | 91.4% |
| Memory after dtype optimisation | 391 MB down to 58 MB (85% saved) |
| Training | 28 epochs with early stopping, best validation AUC 0.655 at epoch 22, 432 s on CPU |
| Test set | 87,226 scored events from held out learners, 49,050 with half life labels |

| Test metric | Mini Birdbrain | HLR baseline | Logistic regression |
|---|---|---|---|
| AUC | **0.671** | 0.538 | 0.609 |
| Brier | **0.0784** | 0.0859 | 0.0796 |
| ECE | 0.0100 | 0.0667 | **0.0049** |
| MAE of recall probability | 0.0988 | 0.0998 | not computed |
| MAE of log2 half life | **2.09** | 3.40 | not computed |

Temperature scaling found T = 1.087. Diagnosing 2,000 words takes 0.62 ms (p50) and 0.98 ms (p95); one state update takes 0.47 ms (p95).

Scheduler check over 500 sessions: mean expected success 0.931 (p10 0.885, median 0.950, p90 0.974); only 2% of sessions land in the 0.78 to 0.82 target band; only 3.6% of learners have any word with predicted recall below 50%.

### Against the PRD targets

| Target | Result | Met |
|---|---|---|
| AUC at least 0.80 | 0.671 | No |
| Beat HLR by at least 3 points | +13.3 points | Yes |
| Beat logistic regression | +6.1 points | Yes |
| Brier at most 0.15 | 0.078 | Yes, but see below |
| ECE at most 0.03 | 0.010 | Yes |
| MAE of recall probability at most 0.12 | 0.099 | Yes, but see below |
| MAE of log2 half life at most 1.2 | 2.09 | No |
| Diagnose latency under 20 ms | 0.98 ms | Yes |
| Memory saving of at least 65% | 85% | Yes |

### How to read these numbers honestly

- **The neural model beats both baselines on AUC, Brier and half life error, but the absolute AUC of 0.671 is far from the 0.80 target.** Likely reasons, none of them tested yet: the base rate is 91%, so there is little to separate; expanding sessions in random order makes outcomes inside one session unpredictable, which caps event level AUC; the behaviour features carry no signal without response times; and I trained on only 1,500 learners for one untuned CPU run. The first eight epochs sat near AUC 0.53 to 0.58 before a sudden jump, so longer runs and tuning may help.
- **The Brier score of 0.0784 is almost the same as a constant predictor.** Always predicting the 91.4% base rate gives about 0.079. So the good Brier and the low ECE show the probabilities are honest, not that the model has strong skill. The ranking metric (AUC) is the better skill signal.
- **The recall probability error of 0.099 is about the same as the HLR baseline (0.100).** I did not compute a constant predictor for it, which would probably be close as well. The half life error of 2.09 log2 units misses the target; the half life labels come from recall rates over at most a handful of trials and are very noisy.
- **The HLR baseline is weak (AUC 0.538) and untuned.** My own implementation may be handicapped, so the margin over HLR may be inflated. Compare with published HLR results before quoting it.
- **The scheduler rarely finds words that are about to be forgotten.** Because accuracy is so high, the model predicts high recall for almost everything, so only 3.6% of learners have a decaying word and sessions fall back to easy comfort words (expected success 0.93, not the intended 0.80). This is a consequence of the data and my fixed 50% threshold, not a crash. Natural fixes, not yet done: rank words by lowest predicted recall relative to the learner's own base rate, and target that learner's average instead of a fixed 0.80.
- **The word embeddings show no structure for confusable words.** The partner ranks were 1751 (in and on), 761 (on and at) and 1810 (by and with) out of about 2,000, with negative or near zero similarity. I make no claim that the model understands these pairs.
- The RAG index was built without FAISS on your machine (plain NumPy search), which is fine for 28 notes.

## Results on synthetic data (earlier build, for reference only)

Before the real dataset was available I trained on a simulator with a known forgetting process (ceiling AUC about 0.85). There the neural model scored AUC 0.833, HLR 0.821 and logistic regression 0.838, so it did not beat logistic regression. Those numbers describe the simulator, not real learners.

The tutor numbers below also come from the synthetic catalog and were **not re run on the real vocabulary**: 100 simulated sessions, scene choice spread over café 18, shop 20, city 5, trip 6, doctor 4, interview 7 and word practice only 40; about 21% of target words appear naturally in a scene's lines, 63% go to word practice and 16% are not covered; zero answer leaks in 265 hint turns with a deliberately leaking provider; 100% CEFR compliance of delivered text; 20 of 20 injection attacks blocked with no false blocks on 20 benign replies. With the real 2,000 word vocabulary expect even more word practice, because only six scenes exist. Re run with `python -m birdcoach.evaluation.tutor_eval` to measure it. These tests use the offline template provider, so they say nothing about real LLM quality.

## What the learner sees

Home (pick a learner), then a words screen with a memory strength bar per word, then the lesson (bird mascot, streamed tutor replies, progress bar, hearts, a goal chip such as "Goal: Say how you pay", a green or red feedback panel with Hint 1 of 3, and a Help button), then results. The scene title and a tag for each word (In the scene or Word practice) are shown. I could only test the UI in a simulated browser, so visual polish is unchecked.

## Answer checking and hints

- **Lenient, goal based checking.** Any sensible answer passes: any drink, "by credit card", "with my card", "No, thank you", typos like "coffe", a bare "cash". Accepted answers that could be better show a green tip. Wrong answers get a specific error type (`incomplete`, `no_method`, `preposition`, `language`, `form`, `missing word`). The rules are hand written patterns with fuzzy matching, not a language model, so unusual but valid phrasings can still be rejected.
- **Hints carry an idea.** Level 1 says what the question wants and gives a pattern; level 2 quotes your own words and says what is missing; level 3 gives the rule with examples that are not the answer; level 4 gives the model answer and why. Code, not the LLM, owns the level. A leak guard blocks any hint that contains the answer of this beat or any later beat.

## Scene library

Six hand written scenes: café and shop (A1), plan a trip, help a visitor in the city and doctor (A2), job interview (B1). `plan_session` picks the scene whose scripted lines contain the most target words and whose level is not above the learner's. Words no scene fits get a short word practice beat ("Now the word bridge. Say a sentence with it."), and if nothing fits the whole session is word practice. Every scripted line is checked against the CEFR lexicon by a unit test.

## Design notes

- The critic runs before streaming: one rewrite is allowed, then a vetted fallback line, which is itself re checked. Time to first token therefore includes the full model call.
- Learner text is length capped, escaped, wrapped in learner tags and screened for injection and off topic requests. Replies that are not English get a "Try in English" hint.
- After each scored exercise the learner state advances one GRU step, checked by a unit test to equal the batch encoder.
- The query side of the model receives per word correct and wrong counts, a deviation from the PRD that was needed because a 40 number state cannot track exposures for thousands of words.
- The tutor JSON field is still called `utterance_es` (a leftover name from the Spanish build) and holds the English line.

## Not done

Hyperparameter tuning and more learners on the real data · the scheduler fix above · a scene generator for arbitrary words (the PRD's LLM written roleplay; the natural next step with a live LLM provider) · tests of the Anthropic, OpenAI and Ollama adapters against live APIs · a teacher written lexicon, grammar notes and test sets (mine are self written) · ablations and multiple seeds on the real data · tutor evaluation on the real vocabulary · mypy cleanliness (about 24 errors) · Docker and CI · real browser visual checks.