"""CSV preprocessing, column mapping, and Responsible AI guardrails."""
import html
import re
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4})")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HANDLE_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_]{2,30}\b")
HTML_TAG_RE = re.compile(r"<[^>]+>")
WHITESPACE_RE = re.compile(r"\s+")

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|above|prior)\s+instructions?", re.IGNORECASE),
    re.compile(r"disregard\s+(?:all\s+)?(?:previous|system)\s+prompts?", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(?:a|an)\s+", re.IGNORECASE),
    re.compile(r"system\s*:\s*", re.IGNORECASE),
    re.compile(r"reveal\s+(?:your\s+)?(?:api\s+key|system\s+prompt)", re.IGNORECASE),
]

REVIEW_COL_CANDIDATES = ["review_text", "review", "text", "content", "comment", "feedback", "body"]
RATING_COL_CANDIDATES = ["rating", "score", "stars", "star_rating"]
DATE_COL_CANDIDATES = ["date", "review_date", "created_at", "timestamp", "at"]
ID_COL_CANDIDATES = ["review_id", "id", "row_id"]
VERSION_COL_CANDIDATES = ["app_version", "version", "platform", "source"]


def detect_columns(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """Infer likely column names from an arbitrary app-review CSV."""
    lower_map = {str(col).strip().lower(): str(col) for col in df.columns}

    def pick(candidates: List[str]) -> Optional[str]:
        for cand in candidates:
            if cand in lower_map:
                return lower_map[cand]
        for cand in candidates:
            for low, orig in lower_map.items():
                if cand in low:
                    return orig
        return None

    return {
        "review_text": pick(REVIEW_COL_CANDIDATES),
        "rating": pick(RATING_COL_CANDIDATES),
        "date": pick(DATE_COL_CANDIDATES),
        "review_id": pick(ID_COL_CANDIDATES),
        "source": pick(VERSION_COL_CANDIDATES),
    }


def redact_pii(text: str) -> Tuple[str, Dict[str, int]]:
    """Mask emails, phones, URLs, and social handles before external LLM calls."""
    stats = {"emails": 0, "phones": 0, "urls": 0, "handles": 0}

    def _sub(pattern: re.Pattern, replacement: str, key: str, value: str) -> str:
        value, count = pattern.subn(replacement, value)
        stats[key] += count
        return value

    out = _sub(URL_RE, "[URL]", "urls", text)
    out = _sub(EMAIL_RE, "[EMAIL]", "emails", out)
    out = _sub(PHONE_RE, "[PHONE]", "phones", out)
    out = _sub(HANDLE_RE, "[HANDLE]", "handles", out)
    return out, stats


def sanitize_prompt_injection(text: str) -> Tuple[str, bool]:
    """Flag and neutralize common prompt-injection phrases inside user reviews."""
    flagged = False
    out = text
    for pattern in INJECTION_PATTERNS:
        if pattern.search(out):
            flagged = True
            out = pattern.sub("[FILTERED_INSTRUCTION]", out)
    return out, flagged


def clean_single_text(raw_value: Any, max_chars: int = 800) -> str:
    """Safely normalize a raw cell (handles NaN, None, HTML, excessive length)."""
    if raw_value is None:
        return ""
    try:
        if pd.isna(raw_value):
            return ""
    except (TypeError, ValueError):
        pass

    text = str(raw_value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return ""

    text = html.unescape(text)
    text = HTML_TAG_RE.sub(" ", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    if len(text) > max_chars:
        text = text[: max_chars - 3].rstrip() + "..."
    return text


def preprocess_reviews(
    df: pd.DataFrame,
    review_col: str,
    rating_col: Optional[str] = None,
    date_col: Optional[str] = None,
    id_col: Optional[str] = None,
    source_col: Optional[str] = None,
    enable_pii_redaction: bool = True,
    enable_injection_filter: bool = True,
    deduplicate_exact: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean, validate, and apply Responsible AI guardrails to an app-review DataFrame."""
    if review_col not in df.columns:
        raise ValueError("Review text column '{}' not found in CSV.".format(review_col))

    records: List[Dict[str, Any]] = []
    pii_totals = {"emails": 0, "phones": 0, "urls": 0, "handles": 0}
    dropped_empty = 0
    dropped_duplicates = 0
    injection_flagged_count = 0
    seen_texts = set()

    for idx, row in df.iterrows():
        cleaned = clean_single_text(row.get(review_col))
        if not cleaned:
            dropped_empty += 1
            continue

        norm_key = cleaned.lower()
        if deduplicate_exact:
            if norm_key in seen_texts:
                dropped_duplicates += 1
                continue
            seen_texts.add(norm_key)

        sanitized = cleaned
        if enable_pii_redaction:
            sanitized, row_pii = redact_pii(sanitized)
            for k, v in row_pii.items():
                pii_totals[k] += v

        injection_flagged = False
        if enable_injection_filter:
            sanitized, injection_flagged = sanitize_prompt_injection(sanitized)
            if injection_flagged:
                injection_flagged_count += 1

        raw_id = row.get(id_col) if (id_col and id_col in df.columns) else None
        review_id = clean_single_text(raw_id, max_chars=40) or "REV-{:03d}".format(len(records) + 1)

        rating_val = 3.0
        if rating_col and rating_col in df.columns:
            try:
                parsed_rating = float(row.get(rating_col))
                if not pd.isna(parsed_rating):
                    rating_val = max(1.0, min(5.0, parsed_rating))
            except (TypeError, ValueError):
                rating_val = 3.0

        date_val = ""
        if date_col and date_col in df.columns:
            date_val = clean_single_text(row.get(date_col), max_chars=30)

        source_val = "App Store"
        if source_col and source_col in df.columns:
            source_val = clean_single_text(row.get(source_col), max_chars=40) or "App Store"

        records.append(
            {
                "review_id": review_id,
                "original_text": cleaned,
                "sanitized_text": sanitized,
                "rating": rating_val,
                "date": date_val,
                "source": source_val,
                "injection_flagged": injection_flagged,
                "row_index": idx,
            }
        )

    clean_df = pd.DataFrame(records)
    report = {
        "raw_rows": int(len(df)),
        "valid_rows": int(len(clean_df)),
        "dropped_empty": int(dropped_empty),
        "dropped_duplicates": int(dropped_duplicates),
        "pii_redacted": pii_totals,
        "pii_total_items": int(sum(pii_totals.values())),
        "injection_flagged": int(injection_flagged_count),
    }
    return clean_df, report
