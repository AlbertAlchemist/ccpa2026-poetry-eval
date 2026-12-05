"""Evaluation metrics and bad-case aggregation for CCPA2026 poetry submissions.

Provides zero-dependency Accuracy, smoothed character-level BLEU-4, schema
validation summary, bad-case telemetry aggregation, and an optional BERTScore hook.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from .official_data import TASK_NAMES
from .official_schema import OfficialSubmissionValidator


def _char_ngrams(chars: list[str], n: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(chars[i : i + n]) for i in range(max(0, len(chars) - n + 1)))


def char_bleu4(reference: str, hypothesis: str) -> float:
    """Compute smoothed character-level BLEU-4 in [0.0, 1.0] for Chinese poetry."""
    ref_chars = list(reference.strip())
    hyp_chars = list(hypothesis.strip())
    if not ref_chars or not hyp_chars:
        return 0.0

    precisions: list[float] = []
    for n in range(1, 5):
        hyp_ngrams = _char_ngrams(hyp_chars, n)
        ref_ngrams = _char_ngrams(ref_chars, n)
        total = sum(hyp_ngrams.values())
        overlap = sum(min(count, ref_ngrams[ng]) for ng, count in hyp_ngrams.items())
        # Add-1 smoothing on higher-order n-grams so short verses do not collapse to 0.
        precisions.append((overlap + 1.0) / (total + 1.0))

    bp = 1.0 if len(hyp_chars) >= len(ref_chars) else math.exp(1.0 - len(ref_chars) / len(hyp_chars))
    geo_mean = math.exp(sum(math.log(p) for p in precisions) / 4.0)
    return round(bp * geo_mean, 4)


def _index_by_idx(rows: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    indexed: dict[int, dict[str, Any]] = {}
    for row in rows:
        if isinstance(row, dict) and "idx" in row:
            try:
                indexed[int(row["idx"])] = row
            except (TypeError, ValueError):
                continue
    return indexed


def _avg(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def _optional_bertscore(refs: list[str], hyps: list[str]) -> float | None:
    if not refs or len(refs) != len(hyps):
        return None
    try:
        from bert_score import score as bert_score_fn  # type: ignore
    except ImportError:
        return None
    _, _, f1 = bert_score_fn(hyps, refs, lang="zh", verbose=False)
    return round(float(f1.mean().item()), 4)


def evaluate_submission(
    submission: dict[str, Any],
    references: dict[str, Any],
    test_data: dict[str, list[dict[str, Any]]] | None = None,
    compute_bertscore: bool = False,
) -> dict[str, Any]:
    """Evaluate a submission dict against reference answers and optional test schema."""
    report: dict[str, Any] = {}
    if test_data is not None:
        schema_errors = OfficialSubmissionValidator().validate(submission, test_data)
        report["schema"] = {
            "valid": len(schema_errors) == 0,
            "error_count": len(schema_errors),
            "errors": schema_errors[:20],
        }

    text_refs: list[str] = []
    text_hyps: list[str] = []

    # Task 1: word gloss, sentence translation, emotion choice
    t1_pred = _index_by_idx(submission.get("task1", []))
    t1_ref = _index_by_idx(references.get("task1", []))
    t1_acc: list[float] = []
    t1_word_bleu: list[float] = []
    t1_sent_bleu: list[float] = []
    for idx, ref in t1_ref.items():
        pred = t1_pred.get(idx, {})
        t1_acc.append(1.0 if pred.get("choose_id") == ref.get("choose_id") else 0.0)
        for word, r_val in (ref.get("ans_qa_words") or {}).items():
            h_val = str((pred.get("ans_qa_words") or {}).get(word, ""))
            t1_word_bleu.append(char_bleu4(str(r_val), h_val))
            text_refs.append(str(r_val))
            text_hyps.append(h_val)
        for sent, r_val in (ref.get("ans_qa_sents") or {}).items():
            h_val = str((pred.get("ans_qa_sents") or {}).get(sent, ""))
            t1_sent_bleu.append(char_bleu4(str(r_val), h_val))
            text_refs.append(str(r_val))
            text_hyps.append(h_val)
    report["task1"] = {
        "count": len(t1_ref),
        "choose_accuracy": _avg(t1_acc),
        "word_char_bleu4": _avg(t1_word_bleu),
        "sent_char_bleu4": _avg(t1_sent_bleu),
    }

    # Task 2: allusion detection flag + explanation
    t2_pred = _index_by_idx(submission.get("task2", []))
    t2_ref = _index_by_idx(references.get("task2", []))
    t2_flag_acc: list[float] = []
    t2_ans_bleu: list[float] = []
    for idx, ref in t2_ref.items():
        pred = t2_pred.get(idx, {})
        t2_flag_acc.append(1.0 if pred.get("flag") == ref.get("flag") else 0.0)
        if ref.get("flag") == 1 and str(ref.get("answer", "")).strip():
            r_ans = str(ref.get("answer", ""))
            h_ans = str(pred.get("answer", ""))
            t2_ans_bleu.append(char_bleu4(r_ans, h_ans))
            text_refs.append(r_ans)
            text_hyps.append(h_ans)
    report["task2"] = {
        "count": len(t2_ref),
        "flag_accuracy": _avg(t2_flag_acc),
        "allusion_char_bleu4": _avg(t2_ans_bleu),
    }

    # Task 3: analogy / verse completion array
    t3_pred = _index_by_idx(submission.get("task3", []))
    t3_ref = _index_by_idx(references.get("task3", []))
    t3_exact: list[float] = []
    t3_bleu: list[float] = []
    for idx, ref in t3_ref.items():
        pred = t3_pred.get(idx, {})
        r_list = [str(x).strip() for x in (ref.get("answer") or [])]
        h_list = [str(x).strip() for x in (pred.get("answer") or [])]
        t3_exact.append(1.0 if r_list == h_list else 0.0)
        t3_bleu.append(char_bleu4("".join(r_list), "".join(h_list)))
    report["task3"] = {
        "count": len(t3_ref),
        "exact_match": _avg(t3_exact),
        "char_bleu4": _avg(t3_bleu),
    }

    # Task 4: critical analysis multiple-choice
    t4_pred = _index_by_idx(submission.get("task4", []))
    t4_ref = _index_by_idx(references.get("task4", []))
    t4_acc: list[float] = []
    for idx, ref in t4_ref.items():
        pred = t4_pred.get(idx, {})
        t4_acc.append(1.0 if pred.get("answer") == ref.get("answer") else 0.0)
    report["task4"] = {
        "count": len(t4_ref),
        "accuracy": _avg(t4_acc),
    }

    if compute_bertscore:
        score_val = _optional_bertscore(text_refs, text_hyps)
        report["bertscore_f1"] = score_val if score_val is not None else "unavailable (install bert-score)"

    return report


def summarize_bad_cases(bad_cases_path: str | Path) -> dict[str, Any]:
    """Summarize bad-case JSONL records by task and error_type."""
    path = Path(bad_cases_path)
    if not path.exists():
        return {"total": 0, "by_task": {}, "by_error_type": {}}

    by_task: Counter[str] = Counter()
    by_error: Counter[str] = Counter()
    total = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        row = json.loads(text)
        total += 1
        by_task[str(row.get("task", "unknown"))] += 1
        by_error[str(row.get("error_type", "unknown"))] += 1

    return {
        "total": total,
        "by_task": dict(by_task),
        "by_error_type": dict(by_error),
    }
