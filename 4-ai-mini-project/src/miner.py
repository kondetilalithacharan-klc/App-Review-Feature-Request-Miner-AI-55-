"""Core AI-55 pipeline: Classification, Feature Clustering, Priority Backlog & User Stories.

Supports both:
- Live Groq LLM API mode (real-time API calls with grounding verification)
- Local Heuristic + TF-IDF Demo Mode (instant offline execution without an API key)
"""
import json
import re
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .groq_client import GroqAPIError, GroqClient, extract_json_object
from .prompts import (
    CLASSIFICATION_SYSTEM_V2,
    CLASSIFICATION_USER_V2,
    CLUSTERING_SYSTEM_PROMPT,
    EXECUTIVE_SUMMARY_SYSTEM_PROMPT,
    USER_STORY_SYSTEM_PROMPT,
)

VALID_CATEGORIES = {
    "Feature Request",
    "Bug Report",
    "UX/Performance",
    "Praise",
    "Other/Spam",
}
VALID_SENTIMENTS = {"Positive", "Neutral", "Negative"}
VALID_URGENCIES = {"High", "Medium", "Low"}

ProgressCallback = Optional[Callable[[int, int, str], None]]

# Heuristic patterns used ONLY in Local Demo Mode
FEATURE_THEMES: List[Tuple[str, str, List[str]]] = [
    (
        "Dark Mode & OLED Theme",
        "Users want a dark or night color theme to reduce eye strain.",
        ["dark mode", "night mode", "night theme", "oled", "dark theme", "eye strain", "bright white"],
    ),
    (
        "Offline Mode & Local Sync",
        "Users want cached offline access with automatic sync when reconnected.",
        ["offline", "no internet", "without wifi", "airplane", "commute", "local cache", "sync later"],
    ),
    (
        "CSV & PDF Export",
        "Users want to export reports and data to CSV, Excel, or PDF.",
        ["export", "csv", "excel", "pdf", "download report", "spreadsheet"],
    ),
    (
        "Biometric & 2FA Security",
        "Users want Face ID, fingerprint unlock, or two-factor authentication.",
        ["face id", "fingerprint", "biometric", "2fa", "two factor", "passcode", "pin lock"],
    ),
    (
        "Custom Notifications & Reminders",
        "Users want granular notification schedules, snooze, and quiet hours.",
        ["notification", "reminder", "alert", "snooze", "quiet hours", "digest"],
    ),
    (
        "Search & Advanced Filters",
        "Users want fast keyword search, tags, and date/category filters.",
        ["search", "filter", "sort by", "tag", "find old"],
    ),
    (
        "Home Screen Widgets & Shortcuts",
        "Users want iOS/Android home-screen widgets and quick-add shortcuts.",
        ["widget", "home screen", "shortcut", "quick add", "lock screen"],
    ),
    (
        "Multi-Language & Accessibility",
        "Users want localization, larger font scaling, and screen-reader support.",
        ["language", "translate", "spanish", "hindi", "font size", "accessibility", "screen reader"],
    ),
]

BUG_KEYWORDS = [
    "crash", "crashes", "crashing", "freeze", "freezes", "frozen", "blank screen",
    "error", "500", "404", "broken", "doesn't open", "won't load", "data loss", "lost my",
    "breaking", "bug", "glitch",
]
FEATURE_KEYWORDS = [
    "please add", "wish there was", "would love", "need ", "support for", "can you add",
    "feature request", "missing", "should have", "let us", "ability to", "allow us",
    "want ", "add ", "export", "dark mode", "offline", "widget", "biometric", "search", "filter",
]
UX_KEYWORDS = [
    "slow", "lag", "laggy", "battery", "confusing", "hard to find", "cluttered",
    "too many clicks", "takes forever", "ui is", "ux",
]
PRAISE_KEYWORDS = [
    "love this", "great app", "amazing", "best app", "works great", "awesome",
    "thank you", "super helpful", "5 stars",
]
SARCASM_PATTERNS = [
    re.compile(r"great job\s+breaking", re.IGNORECASE),
    re.compile(r"thanks\s+for\s+nothing", re.IGNORECASE),
    re.compile(r"love\s+how\s+it\s+crashes", re.IGNORECASE),
    re.compile(r"awesome\s+update.*(?:broke|crash|lost)", re.IGNORECASE),
]


def verify_quote_grounding(quote: str, source_text: str) -> bool:
    """Anti-hallucination check: confirm the cited evidence_quote exists in the review."""
    if not quote or not source_text:
        return False
    norm_q = re.sub(r"\s+", " ", quote.strip().lower())
    norm_s = re.sub(r"\s+", " ", source_text.strip().lower())
    if norm_q in norm_s:
        return True
    # Allow minor punctuation differences by checking overlapping token coverage
    q_tokens = [t for t in re.findall(r"[a-z0-9']+", norm_q) if len(t) > 2]
    if not q_tokens:
        return False
    matched = sum(1 for tok in q_tokens if tok in norm_s)
    return (matched / float(len(q_tokens))) >= 0.75


def _pick_sentence_quote(text: str, keywords: List[str]) -> str:
    parts = [p.strip() for p in re.split(r"[.!?\n]+", text) if p.strip()]
    for part in parts:
        low = part.lower()
        if any(kw in low for kw in keywords):
            return part[:140]
    return (parts[0] if parts else text)[:140]


def _classify_review_local(text: str, rating: float) -> Dict[str, Any]:
    """Deterministic local classifier for Demo Mode (no API key required)."""
    low = text.lower()
    alpha_chars = sum(1 for ch in text if ch.isalpha())
    if alpha_chars < 4:
        return {
            "category": "Other/Spam",
            "sentiment": "Neutral",
            "urgency": "Low",
            "feature_title": "",
            "evidence_quote": text[:80],
            "latency_ms": 1.2,
            "tokens": 0,
            "grounding_verified": True,
            "status": "ok",
            "error": "",
        }

    is_sarcastic = any(p.search(text) for p in SARCASM_PATTERNS)
    has_bug = any(kw in low for kw in BUG_KEYWORDS) or is_sarcastic
    has_ux = any(kw in low for kw in UX_KEYWORDS)
    has_praise = any(kw in low for kw in PRAISE_KEYWORDS) and not is_sarcastic

    matched_theme_title = ""
    matched_theme_kws: List[str] = []
    for title, _, kws in FEATURE_THEMES:
        if any(kw in low for kw in kws):
            matched_theme_title = title
            matched_theme_kws = kws
            break

    has_feature = bool(matched_theme_title) or any(kw in low for kw in FEATURE_KEYWORDS)

    if has_bug:
        category = "Bug Report"
        sentiment = "Negative"
        urgency = "High" if ("crash" in low or "data loss" in low or "lost my" in low or rating <= 2) else "Medium"
        feature_title = matched_theme_title if has_feature else ""
        quote = _pick_sentence_quote(text, BUG_KEYWORDS + matched_theme_kws)
    elif has_feature:
        category = "Feature Request"
        sentiment = "Negative" if rating <= 2.5 else ("Positive" if rating >= 4.0 and has_praise else "Neutral")
        urgency = "High" if (rating <= 2.0 or "urgent" in low or "need " in low or "must" in low) else "Medium"
        if matched_theme_title:
            feature_title = matched_theme_title
        else:
            words = re.findall(r"[A-Za-z0-9]+", text)[:5]
            feature_title = " ".join(words).title() if words else "General Enhancement"
        quote = _pick_sentence_quote(text, matched_theme_kws + FEATURE_KEYWORDS)
    elif has_ux:
        category = "UX/Performance"
        sentiment = "Negative" if rating <= 3.0 else "Neutral"
        urgency = "High" if rating <= 2.0 else "Medium"
        feature_title = "Performance & UX Polish"
        quote = _pick_sentence_quote(text, UX_KEYWORDS)
    elif has_praise or rating >= 4.5:
        category = "Praise"
        sentiment = "Positive"
        urgency = "Low"
        feature_title = ""
        quote = _pick_sentence_quote(text, PRAISE_KEYWORDS)
    else:
        category = "Other/Spam"
        sentiment = "Negative" if rating <= 2.0 else ("Positive" if rating >= 4.0 else "Neutral")
        urgency = "Low"
        feature_title = ""
        quote = text[:120]

    return {
        "category": category,
        "sentiment": sentiment,
        "urgency": urgency,
        "feature_title": feature_title,
        "evidence_quote": quote,
        "latency_ms": 1.5,
        "tokens": 0,
        "grounding_verified": verify_quote_grounding(quote, text),
        "status": "ok",
        "error": "",
    }


def _normalize_classification(raw: Dict[str, Any], source_text: str) -> Dict[str, Any]:
    cat = str(raw.get("category", "Other/Spam")).strip()
    if cat not in VALID_CATEGORIES:
        low_cat = cat.lower()
        if "feature" in low_cat:
            cat = "Feature Request"
        elif "bug" in low_cat or "crash" in low_cat:
            cat = "Bug Report"
        elif "ux" in low_cat or "perf" in low_cat:
            cat = "UX/Performance"
        elif "praise" in low_cat:
            cat = "Praise"
        else:
            cat = "Other/Spam"

    sent = str(raw.get("sentiment", "Neutral")).strip().title()
    if sent not in VALID_SENTIMENTS:
        sent = "Neutral"

    urg = str(raw.get("urgency", "Medium")).strip().title()
    if urg not in VALID_URGENCIES:
        urg = "Medium"

    title = str(raw.get("feature_title", "") or "").strip()
    if cat in {"Praise", "Other/Spam"}:
        title = ""

    quote = str(raw.get("evidence_quote", "") or "").strip()
    grounded = verify_quote_grounding(quote, source_text)
    if not quote:
        quote = source_text[:120]
        grounded = True

    return {
        "category": cat,
        "sentiment": sent,
        "urgency": urg,
        "feature_title": title,
        "evidence_quote": quote,
        "grounding_verified": grounded,
    }


def classify_reviews(
    clean_df: pd.DataFrame,
    client: Optional[GroqClient] = None,
    use_live_ai: bool = False,
    on_progress: ProgressCallback = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Classify each sanitized review in real time via Groq LLM or Local Demo Mode."""
    rows: List[Dict[str, Any]] = []
    total = len(clean_df)
    latencies: List[float] = []
    total_tokens = 0
    failures = 0

    for i, (_, rec) in enumerate(clean_df.iterrows()):
        review_id = rec["review_id"]
        text = rec["sanitized_text"]
        rating = float(rec["rating"])

        if on_progress:
            on_progress(i + 1, total, "Classifying {} ({}/{})".format(review_id, i + 1, total))

        if use_live_ai and client and client.is_configured():
            user_prompt = CLASSIFICATION_USER_V2.format(review_text=text, rating=rating)
            try:
                res = client.chat_completion(
                    system_prompt=CLASSIFICATION_SYSTEM_V2,
                    user_prompt=user_prompt,
                    temperature=0.05,
                    max_tokens=300,
                    json_mode=True,
                )
                parsed = extract_json_object(res["content"])
                norm = _normalize_classification(parsed, text)
                latency = float(res["latency_ms"])
                tokens = int(res["total_tokens"])
                status = "ok"
                err = ""
            except (GroqAPIError, ValueError, json.JSONDecodeError) as exc:
                failures += 1
                fallback = _classify_review_local(text, rating)
                norm = {
                    "category": fallback["category"],
                    "sentiment": fallback["sentiment"],
                    "urgency": fallback["urgency"],
                    "feature_title": fallback["feature_title"],
                    "evidence_quote": fallback["evidence_quote"],
                    "grounding_verified": fallback["grounding_verified"],
                }
                latency = 0.0
                tokens = 0
                status = "fallback"
                err = str(exc)
        else:
            local = _classify_review_local(text, rating)
            norm = {
                "category": local["category"],
                "sentiment": local["sentiment"],
                "urgency": local["urgency"],
                "feature_title": local["feature_title"],
                "evidence_quote": local["evidence_quote"],
                "grounding_verified": local["grounding_verified"],
            }
            latency = local["latency_ms"]
            tokens = 0
            status = "demo"
            err = ""

        latencies.append(latency)
        total_tokens += tokens
        rows.append(
            {
                "review_id": review_id,
                "review_text": text,
                "rating": rating,
                "date": rec.get("date", ""),
                "source": rec.get("source", ""),
                "category": norm["category"],
                "sentiment": norm["sentiment"],
                "urgency": norm["urgency"],
                "feature_title": norm["feature_title"],
                "evidence_quote": norm["evidence_quote"],
                "grounding_verified": norm["grounding_verified"],
                "injection_flagged": bool(rec.get("injection_flagged", False)),
                "latency_ms": latency,
                "tokens": tokens,
                "api_status": status,
                "error": err,
            }
        )

    classified_df = pd.DataFrame(rows)
    telemetry = {
        "total_classified": int(len(classified_df)),
        "api_failures": int(failures),
        "avg_latency_ms": round(float(np.mean(latencies)) if latencies else 0.0, 1),
        "total_tokens": int(total_tokens),
        "grounding_pass_rate": round(
            float(classified_df["grounding_verified"].mean() * 100.0) if len(classified_df) else 100.0,
            1,
        ),
    }
    return classified_df, telemetry


def _cluster_local_tfidf(feature_df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Cluster feature requests locally using theme matching + TF-IDF cosine similarity."""
    clusters_map: Dict[str, Dict[str, Any]] = {}
    unmatched_rows: List[Dict[str, Any]] = []

    for _, row in feature_df.iterrows():
        rid = row["review_id"]
        title = str(row.get("feature_title", "") or "").strip()
        text_low = (title + " " + str(row.get("review_text", ""))).lower()

        assigned_name = None
        assigned_desc = ""
        for theme_name, theme_desc, kws in FEATURE_THEMES:
            if title == theme_name or any(kw in text_low for kw in kws):
                assigned_name = theme_name
                assigned_desc = theme_desc
                break

        if assigned_name:
            if assigned_name not in clusters_map:
                clusters_map[assigned_name] = {
                    "cluster_name": assigned_name,
                    "description": assigned_desc,
                    "review_ids": [],
                }
            clusters_map[assigned_name]["review_ids"].append(rid)
        else:
            unmatched_rows.append(row.to_dict())

    if unmatched_rows:
        texts = [
            (r.get("feature_title") or r.get("review_text") or "") for r in unmatched_rows
        ]
        if len(texts) == 1:
            r = unmatched_rows[0]
            cname = r.get("feature_title") or "General Enhancement"
            clusters_map[cname] = {
                "cluster_name": cname,
                "description": "User-requested capability based on review feedback.",
                "review_ids": [r["review_id"]],
            }
        else:
            vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            mat = vec.fit_transform(texts)
            sim = cosine_similarity(mat)
            visited = set()
            for idx, row in enumerate(unmatched_rows):
                if idx in visited:
                    continue
                visited.add(idx)
                group_ids = [row["review_id"]]
                for jdx in range(idx + 1, len(unmatched_rows)):
                    if jdx not in visited and sim[idx, jdx] >= 0.25:
                        visited.add(jdx)
                        group_ids.append(unmatched_rows[jdx]["review_id"])
                cname = row.get("feature_title") or "General Enhancement {}".format(idx + 1)
                if cname in clusters_map:
                    clusters_map[cname]["review_ids"].extend(group_ids)
                else:
                    clusters_map[cname] = {
                        "cluster_name": cname,
                        "description": "Grouped from {} similar user review(s).".format(len(group_ids)),
                        "review_ids": group_ids,
                    }

    return list(clusters_map.values())


def cluster_feature_requests(
    classified_df: pd.DataFrame,
    include_ux: bool = True,
    client: Optional[GroqClient] = None,
    use_live_ai: bool = False,
) -> List[Dict[str, Any]]:
    """Cluster extracted feature requests into canonical themes while preserving every review_id."""
    if classified_df.empty:
        return []

    target_cats = {"Feature Request"}
    if include_ux:
        target_cats.add("UX/Performance")

    mask = classified_df["category"].isin(target_cats) | (
        classified_df["feature_title"].astype(str).str.strip() != ""
    )
    feature_df = classified_df[mask].copy()
    if feature_df.empty:
        return []

    valid_ids = list(feature_df["review_id"].tolist())

    if use_live_ai and client and client.is_configured():
        items_payload = [
            {
                "review_id": r["review_id"],
                "feature_title": r["feature_title"] or r["category"],
                "evidence_quote": r["evidence_quote"],
            }
            for _, r in feature_df.iterrows()
        ]
        try:
            res = client.chat_completion(
                system_prompt=CLUSTERING_SYSTEM_PROMPT,
                user_prompt="Cluster these feature requests:\n" + json.dumps(items_payload, indent=2),
                temperature=0.1,
                max_tokens=1400,
                json_mode=True,
            )
            parsed = extract_json_object(res["content"])
            raw_clusters = parsed.get("clusters") or []
            seen_ids = set()
            clean_clusters: List[Dict[str, Any]] = []
            valid_id_set = set(valid_ids)
            for cl in raw_clusters:
                rids = [rid for rid in (cl.get("review_ids") or []) if rid in valid_id_set and rid not in seen_ids]
                if not rids:
                    continue
                seen_ids.update(rids)
                clean_clusters.append(
                    {
                        "cluster_name": str(cl.get("cluster_name", "Unnamed Feature")).strip()[:60],
                        "description": str(cl.get("description", "")).strip(),
                        "review_ids": rids,
                    }
                )
            missing_ids = [rid for rid in valid_ids if rid not in seen_ids]
            if missing_ids:
                clean_clusters.append(
                    {
                        "cluster_name": "Additional Feature Requests",
                        "description": "Feature requests not assigned to a primary theme.",
                        "review_ids": missing_ids,
                    }
                )
            if clean_clusters:
                return clean_clusters
        except (GroqAPIError, ValueError, json.JSONDecodeError):
            pass

    return _cluster_local_tfidf(feature_df)


def build_prioritized_backlog(
    classified_df: pd.DataFrame,
    clusters: List[Dict[str, Any]],
) -> pd.DataFrame:
    """Compute deterministic Priority Score (0-100) and P0-P3 tier for each feature cluster."""
    if classified_df.empty or not clusters:
        return pd.DataFrame()

    total_mentions = max(1, sum(len(c["review_ids"]) for c in clusters))
    by_id = classified_df.set_index("review_id")
    backlog_rows: List[Dict[str, Any]] = []

    for cl in clusters:
        rids = [rid for rid in cl["review_ids"] if rid in by_id.index]
        if not rids:
            continue
        sub = by_id.loc[rids]
        if isinstance(sub, pd.Series):
            sub = sub.to_frame().T

        mentions = len(sub)
        avg_rating = float(pd.to_numeric(sub["rating"], errors="coerce").fillna(3.0).mean())
        urg_weights = sub["urgency"].map({"High": 1.0, "Medium": 0.55, "Low": 0.2}).fillna(0.5)
        avg_urgency_weight = float(urg_weights.mean())

        mention_score = min(45.0, (mentions / float(total_mentions)) * 110.0)
        urgency_score = avg_urgency_weight * 30.0
        rating_impact_score = max(0.0, min(25.0, ((5.0 - avg_rating) / 4.0) * 25.0))
        priority_score = round(min(100.0, mention_score + urgency_score + rating_impact_score), 1)

        if priority_score >= 70.0:
            tier = "P0 - Critical"
        elif priority_score >= 50.0:
            tier = "P1 - High"
        elif priority_score >= 30.0:
            tier = "P2 - Medium"
        else:
            tier = "P3 - Low"

        quotes = [str(q).strip() for q in sub["evidence_quote"].tolist() if str(q).strip()][:3]
        high_urg_count = int((sub["urgency"] == "High").sum())

        backlog_rows.append(
            {
                "cluster_name": cl["cluster_name"],
                "priority_tier": tier,
                "priority_score": priority_score,
                "mentions": int(mentions),
                "high_urgency_mentions": high_urg_count,
                "avg_rating": round(avg_rating, 2),
                "description": cl.get("description", ""),
                "review_ids": ", ".join(rids),
                "sample_quotes": quotes,
            }
        )

    backlog_df = pd.DataFrame(backlog_rows)
    if not backlog_df.empty:
        backlog_df = backlog_df.sort_values(
            by=["priority_score", "mentions"], ascending=[False, False]
        ).reset_index(drop=True)
    return backlog_df


def generate_user_stories(
    backlog_df: pd.DataFrame,
    top_n: int = 5,
    client: Optional[GroqClient] = None,
    use_live_ai: bool = False,
) -> List[Dict[str, Any]]:
    """Generate grounded Agile User Stories + Given/When/Then acceptance criteria."""
    if backlog_df.empty:
        return []

    stories: List[Dict[str, Any]] = []
    for _, row in backlog_df.head(top_n).iterrows():
        cname = row["cluster_name"]
        quotes = row["sample_quotes"] or []
        tier = row["priority_tier"]
        score = row["priority_score"]
        mentions = int(row["mentions"])

        story_data: Optional[Dict[str, Any]] = None
        if use_live_ai and client and client.is_configured():
            prompt = (
                "Feature Cluster: {}\nPriority: {} (Score: {})\nUser Quotes:\n- {}".format(
                    cname, tier, score, "\n- ".join(quotes)
                )
            )
            try:
                res = client.chat_completion(
                    system_prompt=USER_STORY_SYSTEM_PROMPT,
                    user_prompt=prompt,
                    temperature=0.2,
                    max_tokens=450,
                    json_mode=True,
                )
                parsed = extract_json_object(res["content"])
                if parsed.get("user_story") and isinstance(parsed.get("acceptance_criteria"), list):
                    story_data = {
                        "user_story": str(parsed["user_story"]).strip(),
                        "acceptance_criteria": [str(x).strip() for x in parsed["acceptance_criteria"][:3]],
                        "estimated_effort": str(parsed.get("estimated_effort", "Medium")).strip(),
                    }
            except (GroqAPIError, ValueError, json.JSONDecodeError):
                story_data = None

        if story_data is None:
            benefit = (row.get("description") or "solve the pain point reported in user reviews").rstrip(".")
            story_data = {
                "user_story": "As an active app user, I want {}, so that {}.".format(
                    cname, benefit[0].lower() + benefit[1:] if len(benefit) > 1 else benefit
                ),
                "acceptance_criteria": [
                    "Given an authenticated user on mobile or web, When they access {}, Then the feature works without crashing.".format(cname),
                    "Given the user enables or triggers {}, When settings are saved, Then preferences persist across app restarts.".format(cname),
                    "Given edge-case network or input conditions, When {} runs, Then clear feedback is shown to the user.".format(cname),
                ],
                "estimated_effort": "Medium" if mentions >= 3 else "Low",
            }

        stories.append(
            {
                "cluster_name": cname,
                "priority_tier": tier,
                "priority_score": score,
                "mentions": mentions,
                "avg_rating": row["avg_rating"],
                "estimated_effort": story_data["estimated_effort"],
                "user_story": story_data["user_story"],
                "acceptance_criteria": story_data["acceptance_criteria"],
                "evidence_quotes": quotes,
                "review_ids": row["review_ids"],
            }
        )
    return stories


def generate_markdown_report(
    classified_df: pd.DataFrame,
    backlog_df: pd.DataFrame,
    stories: List[Dict[str, Any]],
    prep_report: Dict[str, Any],
    client: Optional[GroqClient] = None,
    use_live_ai: bool = False,
) -> str:
    """Build a complete downloadable Markdown product backlog & executive report."""
    cat_counts = (
        classified_df["category"].value_counts().to_dict() if not classified_df.empty else {}
    )
    metrics_payload = {
        "total_valid_reviews": int(len(classified_df)),
        "category_breakdown": cat_counts,
        "pii_items_redacted": int(prep_report.get("pii_total_items", 0)),
        "clusters_discovered": int(len(backlog_df)),
    }

    exec_summary = ""
    if use_live_ai and client and client.is_configured() and not backlog_df.empty:
        top_clusters = backlog_df.head(5)[
            ["cluster_name", "priority_tier", "priority_score", "mentions", "avg_rating"]
        ].to_dict("records")
        try:
            res = client.chat_completion(
                system_prompt=EXECUTIVE_SUMMARY_SYSTEM_PROMPT,
                user_prompt="Verified metrics:\n{}\n\nTop clusters:\n{}".format(
                    json.dumps(metrics_payload, indent=2),
                    json.dumps(top_clusters, indent=2),
                ),
                temperature=0.1,
                max_tokens=300,
                json_mode=False,
            )
            exec_summary = res["content"].strip()
        except GroqAPIError:
            exec_summary = ""

    if not exec_summary:
        lines = [
            "- **Total Valid Reviews Analyzed:** {}".format(metrics_payload["total_valid_reviews"]),
            "- **Category Breakdown:** {}".format(
                ", ".join("{}: {}".format(k, v) for k, v in cat_counts.items()) or "None"
            ),
            "- **PII Items Redacted Before AI Processing:** {}".format(
                metrics_payload["pii_items_redacted"]
            ),
            "- **Feature Clusters Identified:** {}".format(metrics_payload["clusters_discovered"]),
        ]
        exec_summary = "\n".join(lines)

    md = [
        "# App Review Feature-Request Miner (AI-55) — Backlog Report",
        "",
        "## Executive Summary",
        exec_summary,
        "",
        "## Prioritized Feature Backlog",
        "",
        "| Priority | Score | Feature Cluster | Mentions | Avg Rating | Source Review IDs |",
        "|---|---:|---|---:|---:|---|",
    ]
    for _, r in backlog_df.iterrows():
        md.append(
            "| {} | {} | {} | {} | {} | {} |".format(
                r["priority_tier"],
                r["priority_score"],
                r["cluster_name"],
                r["mentions"],
                r["avg_rating"],
                r["review_ids"],
            )
        )

    md.append("")
    md.append("## Agile User Stories & Acceptance Criteria")
    for idx, st_item in enumerate(stories, start=1):
        md.extend(
            [
                "",
                "### {}. {} ({} | Score: {})".format(
                    idx, st_item["cluster_name"], st_item["priority_tier"], st_item["priority_score"]
                ),
                "- **User Story:** {}".format(st_item["user_story"]),
                "- **Estimated Effort:** {}".format(st_item["estimated_effort"]),
                "- **Acceptance Criteria:**",
            ]
        )
        for ac in st_item["acceptance_criteria"]:
            md.append("  - {}".format(ac))
        md.append("- **Grounded User Quotes:**")
        for q in st_item["evidence_quotes"]:
            md.append('  - "{}"'.format(q))

    return "\n".join(md)
