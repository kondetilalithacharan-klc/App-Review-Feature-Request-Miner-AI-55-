# Prompts Used in App Review Feature-Request Miner (`AI-55`)

All prompts are defined in [`src/prompts.py`](./src/prompts.py).

## 1. Review Classification — Baseline (`v1`) vs. Improved (`v2`)

### Baseline (`v1`)
- **System:** `You analyze app store reviews. Tell me the category, sentiment, and feature requested.`
- **User:** `Classify this app review: {review_text}. Return JSON with category, sentiment, urgency, feature_title.`

### Improved (`v2`)
- Enforces exact JSON schema (`category`, `sentiment`, `urgency`, `feature_title`, `evidence_quote`).
- Isolates untrusted review input inside `<review_text>...</review_text>`.
- Adds explicit rules for:
  1. **Mixed intent** (crash/data loss + feature request -> `Bug Report` + `High` urgency, while retaining `feature_title`).
  2. **Sarcasm** (*"Great job breaking login!"* -> `Negative` + `Bug Report`).
  3. **Grounding** (`evidence_quote` must be copied verbatim from the review).
  4. **Low-signal / emoji-only** inputs (`Other/Spam`).

## 2. Feature-Request Clustering Prompt
- Groups extracted feature items into canonical `cluster_name` themes while requiring every input `review_id` to appear in **exact one** cluster.

## 3. Agile User Story & Acceptance Criteria Prompt
- Generates one `As a / I want / So that` User Story + 3 testable `Given / When / Then` acceptance criteria + `estimated_effort`, constrained strictly to the cluster's verbatim user quotes.

## 4. Executive Summary Prompt
- Generates a `<160` word stakeholder brief citing **only** numbers present in the Python-verified metrics JSON.
