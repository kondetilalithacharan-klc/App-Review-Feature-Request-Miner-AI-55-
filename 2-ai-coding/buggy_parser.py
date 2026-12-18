"""Initial AI-generated review parser containing two real-world bugs:
1. Fails when LLM wraps JSON in ```json markdown fences.
2. Crashes with AttributeError when Pandas loads an empty CSV cell as float('nan').
"""
import json
import pandas as pd


def parse_llm_json(raw_text: str) -> dict:
    # BUG 1: Assumes raw_text has no markdown fences or leading text.
    return json.loads(raw_text)


def clean_reviews(df: pd.DataFrame) -> list:
    cleaned = []
    for row in df.to_dict("records"):
        # BUG 2: Crashes if row["review_text"] is NaN (float) or None.
        text = row["review_text"].strip()
        if text:
            cleaned.append(text)
    return cleaned


if __name__ == "__main__":
    sample_llm_output = '```json\n{"category": "Feature Request", "sentiment": "Neutral"}\n```'
    sample_df = pd.DataFrame({"review_text": ["Need dark mode", float("nan"), "Great app"]})
    print(parse_llm_json(sample_llm_output))
    print(clean_reviews(sample_df))
