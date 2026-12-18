# Productivity Sample 3: AI-Generated Presentation Slide Outline

## AI-Generated Output

### Slide 1: Title & Problem Statement
- **Title:** App Review Feature-Request Miner (`AI-55`)
- **Problem:** Product teams spend hours manually reading noisy app-store reviews and miss high-impact feature requests buried alongside bugs and spam.

### Slide 2: Real-Time Solution Architecture
- **Stack:** Streamlit UI + Pandas Preprocessing + Groq LLM (`llama-3.3-70b-versatile`) + Responsible AI Guardrails.
- **Pipeline:** CSV Upload -> PII Redaction -> AI Classification -> Semantic Clustering -> Priority Scoring -> Agile User Stories.

### Slide 3: Live Demo Walkthrough
- Upload real app reviews CSV (`sample_reviews.csv`).
- Inspect real-time classification latency, clustered themes, `P0–P3` backlog, and downloadable User Stories.

### Slide 4: Testing & Failure Analysis
- Tested across normal reviews and edge cases (empty rows, sarcasm, mixed bug+feature, prompt injection).
- Recorded pass/fail metrics and fixed markdown-fenced JSON parsing + `NaN` crashes.

### Slide 5: Prompt Improvement (`v1` -> `v2`)
- **Change:** Added strict JSON schema, mixed-intent tie-breaker rule, and mandatory verbatim `evidence_quote`.
- **Result:** JSON validity rose from 62.5% to 100%, and feature hallucination dropped to 0%.

### Slide 6: Responsible AI & Future Roadmap
- Regex PII masking before API calls, prompt-injection sanitization, and verbatim quote grounding.
- Next: Direct Google Play / App Store API connector and multi-language translation.

## What I Verified (Human-in-the-Loop Check)
- **Alignment with T.I.M.E. Rubric:** Verified that all 6 required mini-project elements (Problem, Solution, Working Demo, Testing, Improvement, Responsible AI) are explicitly covered in the 6 slides.
- **Model & Stack Accuracy:** Replaced a generic `"OpenAI GPT-4"` reference the AI initially guessed with our actual stack (`Groq API`, `Streamlit`, `Pandas`).
- **Metrics Consistency:** Checked that Slide 5's `v1 -> v2` metrics match the recorded test results in `4-ai-mini-project/testing_and_improvement.md`.
