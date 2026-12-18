# 2. AI-Assisted Coding & Debugging Log

This folder documents a real bug introduced in AI-generated code during the development of **App Review Feature-Request Miner (AI-55)**, how it was discovered during real CSV testing, and the verified fix.

## Files
- [`buggy_parser.py`](./buggy_parser.py) — Initial AI-generated JSON parser and CSV cleaner that crashed on real inputs.
- [`fixed_parser.py`](./fixed_parser.py) — Debugged and hardened version with safe JSON extraction and Pandas `NaN` handling.

---

## Bug Report & Root-Cause Explanation

### 1. What the AI Wrote Initially
When asked to write a helper that parses Groq LLM JSON responses and extracts feature requests from a Pandas DataFrame, the AI wrote:
```python
data = json.loads(llm_response_text)
for row in df.to_dict("records"):
    text = row["review_text"].strip()
```

### 2. How I Found the Bug
While testing with a real exported app-store CSV (`sample_reviews.csv` + edge-case rows), the pipeline crashed with two errors:
1. **`json.JSONDecodeError: Expecting value: line 1 column 1 (char 0)`** — Even when instructed to return raw JSON, the LLM occasionally wrapped its output in markdown code fences (` ```json ... ``` `) or added a short preamble before `{`.
2. **`AttributeError: 'float' object has no attribute 'strip'`** — Empty cells in the CSV were loaded by Pandas as `float('nan')`, causing `.strip()` to crash mid-batch!

### 3. The Fix Applied
1. Added `extract_json_object(raw_text)` to strip markdown fences (` ```json ` / ` ``` `) and locate the outermost balanced `{ ... }` JSON object before calling `json.loads()`.
2. Added explicit `pd.isna(value)` / `isinstance(value, str)` checks and `df.dropna` / string coercion so `NaN` or numeric review cells are safely normalized instead of throwing `AttributeError`.

### 4. Verification
Running `python fixed_parser.py` executes both cases (` ```json ` fenced LLM output + a DataFrame containing `None` / `float('nan')` rows) and passes without error.
