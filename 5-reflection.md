# 5. Personal Reflection — Generative AI Module

## 1. What AI Did Well
- **Speed of Prototyping:** Using AI assistance, I went from a problem statement (`App Review Feature-Request Miner, AI-55`) to a modular Streamlit + Pandas + Groq API application with interactive charts and exports in a fraction of the usual development time.
- **Unstructured-to-Structured Transformation:** When given a strict JSON schema and explicit rules, the Groq LLM excelled at turning messy, informal app-store reviews into clean categories, sentiment labels, and Agile User Stories.
- **Semantic Grouping:** The LLM recognized that `"need night theme"`, `"OLED black UI"`, and `"dark mode hurts eyes less"` all express the same underlying feature request—something naive keyword matching often misses.

## 2. Where AI Failed
- **Format Drift (Markdown Fences):** Even when told to output JSON, early prompts returned ` ```json ... ``` ` wrappers or conversational preambles that broke `json.loads()`.
- **Edge-Case Data Assumptions:** AI-generated Python code assumed every CSV cell was a clean `str`, crashing with `AttributeError` when Pandas loaded blank cells as `float('nan')`.
- **Hallucinated Acceptance Criteria & Over-Eager Inferences:** Without verbatim quote grounding, the model occasionally invented product features (like admin dashboards or cloud sync) that the reviewer never asked for, or misread sarcastic praise (`"Great job breaking login again!"`) as positive sentiment.

## 3. What I Learned
- **Prompt Engineering Is Iterative Engineering:** Adding explicit edge-case rules (e.g., mixed bug + feature priority, sarcasm handling, mandatory `evidence_quote`) measurably turned an unreliable prompt into a production-ready workflow.
- **Keep Deterministic Math Out of the LLM:** LLMs should classify and summarize language, while Python/Pandas should calculate exact counts, percentages, and numerical priority scores.
- **Responsible AI Starts Before the API Call:** User reviews frequently contain emails, phone numbers, or prompt-injection attempts. Sanitizing PII locally before sending text to an external API is essential.

## 4. What I Will Do Differently Next Time
- **Write Adversarial Test Cases First:** Instead of testing only "happy-path" reviews, I will start every AI project with empty rows, emojis, mixed intents, sarcasm, and prompt-injection strings.
- **Build Hybrid Fallbacks:** Designing a deterministic/local fallback alongside the live Groq API makes demos resilient against rate limits, missing keys, or network outages.
- **Always Verify Numerical Claims:** I will never copy AI-generated statistics into an email or slide deck without cross-checking them against Pandas aggregations.
