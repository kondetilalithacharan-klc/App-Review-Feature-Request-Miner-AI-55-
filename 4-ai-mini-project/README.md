# App Review Feature-Request Miner (`AI-55`)

**T.I.M.E. Generative AI Module — Individual AI Mini-Project**

## 1. Problem Statement
Product teams spend hours manually reading noisy app-store reviews and miss high-impact feature requests buried alongside bug reports, duplicates, and spam.

## 2. Solution Overview (Step-by-Step)
The **App Review Feature-Request Miner (`AI-55`)** is a real-time **Streamlit + Pandas + Groq LLM** web application that transforms raw CSV app reviews into a prioritized product backlog and Agile User Stories:

1. **CSV Upload & Preprocessing (`src/preprocessor.py`):** Accepts custom CSV uploads, built-in sample/edge-case CSVs, or live pasted reviews; auto-maps columns; removes empty/`NaN` rows and exact duplicates.
2. **Responsible AI Guardrails (`src/preprocessor.py`):** Masks PII (`[EMAIL]`, `[PHONE]`, `[URL]`, `[HANDLE]`) and neutralizes prompt-injection patterns *before* any review leaves the local app.
3. **Real-Time AI Review Classification (`src/groq_client.py`, `src/miner.py`):** Calls Groq Chat Completions (`llama-3.3-70b-versatile` / `llama-3.1-8b-instant` / `mixtral-8x7b-32768`) in real time with JSON mode and exponential backoff retry (plus an offline Local Demo Engine fallback when no API key is supplied). Classifies each review into `Feature Request`, `Bug Report`, `UX/Performance`, `Praise`, or `Other/Spam` with sentiment, urgency, `feature_title`, and a verbatim `evidence_quote`.
4. **Semantic Feature-Request Clustering (`src/miner.py`):** Groups equivalent feature asks (e.g., *"dark mode"*, *"night theme"*, *"OLED dark UI"*) while enforcing 100% `review_id` preservation.
5. **Prioritized Backlog (`src/miner.py`):** Computes a deterministic Priority Score (`0–100`) combining mention share (45 pts), urgency weight (30 pts), and low-rating impact (25 pts) to assign `P0 Critical` through `P3 Low`.
6. **Agile User Stories & Exports (`src/miner.py`):** Generates grounded `As a / I want / So that` User Stories with 3 `Given/When/Then` acceptance criteria and exports CSV, JSON, and Markdown reports.

See [`prompts.md`](./prompts.md) for all system/user prompts used.

## 3. Working Demo — Quick Start (Local Real-Time Run)

```bash
cd 4-ai-mini-project
pip install -r requirements.txt
python -m streamlit run app.py
```

- **Live Groq API Mode:** Enter your Groq API key (`gsk_...`) in the sidebar (or set `GROQ_API_KEY`), click **Test Groq Connection**, select any CSV or paste reviews, and click **Run Real-Time Feature Miner**.
- **Local Demo Mode:** Works immediately without an API key using the built-in TF-IDF + heuristic classifier for instant real-time demonstrations.

## 4. Testing & Failure Observations
Tested across **24 real-world sample reviews** (`data/sample_reviews.csv`), **10 adversarial edge-case reviews** (`data/edge_cases_reviews.csv`), and an **8-case automated benchmark** (`tests/test_ai55.py`, `src/evaluator.py`).  
Full results, failure observations, and the `v1 -> v2` improvement metrics are recorded in [`testing_and_improvement.md`](./testing_and_improvement.md).

## 5. Improvement Evidence (`v1` -> `v2`)
- **Single Change Made:** Replaced the baseline open-ended prompt (`v1`) with a strict schema-enforced, mixed-intent tie-breaker, sarcasm-aware, verbatim `evidence_quote` grounded prompt (`v2`) paired with `<review_text>` isolation delimiters.
- **Measured Impact (8-case benchmark):** Classification accuracy improved from **50.0% (`4/8`)** to **100.0% (`8/8`)**, JSON parse validity improved from **75.0%** to **100.0%**, and verbatim quote grounding reached **100.0%**.

## 6. Responsible AI Checks Applied
- **Hallucination Mitigation:** Every extracted feature and User Story requires a verbatim `evidence_quote` verified programmatically against the sanitized review text (`verify_quote_grounding`). Numerical priority scores and percentages are computed deterministically in Python/Pandas rather than guessed by the LLM.
- **Privacy Protection (PII Redaction):** Regex redaction replaces emails, phone numbers, URLs, and `@handles` with tokens (`[EMAIL]`, `[PHONE]`, `[URL]`, `[HANDLE]`) prior to Groq API transmission.
- **Prompt-Injection Defense:** Reviews are wrapped inside `<review_text>...</review_text>` tags and scanned for instruction-override attempts (`ignore previous instructions`, `system:`, etc.).

## 7. Deployment
See [`deployment.md`](./deployment.md) for Streamlit Community Cloud and local deployment steps.
