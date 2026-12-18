"""Fixed review parser with safe JSON fence extraction and NaN-safe Pandas cleaning."""
import json
import re
from typing import Any, Dict, List
import pandas as pd


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Safely parse JSON from LLM output, stripping markdown fences if present."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Empty LLM response text.")

    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise


def clean_reviews(df: pd.DataFrame, column: str = "review_text") -> List[str]:
    """Extract non-empty review strings safely without crashing on NaN/None/numbers."""
    if column not in df.columns:
        raise KeyError("Missing column: {}".format(column))

    cleaned: List[str] = []
    for value in df[column].tolist():
        if pd.isna(value):
            continue
        text = str(value).strip()
        if text and text.lower() != "nan":
            cleaned.append(text)
    return cleaned


if __name__ == "__main__":
    sample_llm_output = 'Here is the JSON:\n```json\n{"category": "Feature Request", "sentiment": "Neutral"}\n```'
    sample_df = pd.DataFrame({"review_text": ["Need dark mode", float("nan"), None, "Great app!"]})

    parsed = extract_json_object(sample_llm_output)
    reviews = clean_reviews(sample_df)
    assert parsed["category"] == "Feature Request"
    assert reviews == ["Need dark mode", "Great app!"]
    print("Fixed parser passed:", parsed, reviews)
