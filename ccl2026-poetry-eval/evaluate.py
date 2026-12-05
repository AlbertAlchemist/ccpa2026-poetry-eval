"""CLI for evaluating CCPA2026 submissions against reference answers and schema."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.evaluator import evaluate_submission, summarize_bad_cases
from src.official_data import OfficialDataIO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", required=True, help="Path to submission.json")
    parser.add_argument("--ref-dir", required=True, help="Directory containing reference submission.json")
    parser.add_argument("--test-dir", default="", help="Optional test-data directory for schema validation")
    parser.add_argument("--bad-cases", default="", help="Optional bad_cases.jsonl path to summarize")
    parser.add_argument("--bertscore", action="store_true", help="Compute optional BERTScore if bert-score is installed")
    args = parser.parse_args()

    submission = json.loads(Path(args.submission).read_text(encoding="utf-8-sig"))
    ref_path = Path(args.ref_dir)
    if ref_path.is_dir():
        ref_path = ref_path / "submission.json"
    references = json.loads(ref_path.read_text(encoding="utf-8-sig"))

    test_data = OfficialDataIO(test_dir=args.test_dir).load_all_test() if args.test_dir else None
    report = evaluate_submission(
        submission=submission,
        references=references,
        test_data=test_data,
        compute_bertscore=args.bertscore,
    )
    if args.bad_cases:
        report["bad_cases"] = summarize_bad_cases(args.bad_cases)

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
