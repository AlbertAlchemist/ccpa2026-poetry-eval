import json
from pathlib import Path

from src.bad_cases import BadCaseRecorder
from src.evaluator import char_bleu4, evaluate_submission, summarize_bad_cases
from src.official_data import OfficialDataIO
from src.official_pipeline import run_official_submission
from src.official_schema import OfficialSubmissionValidator


SAMPLES_TEST_DIR = Path(__file__).resolve().parents[1] / "samples" / "mock_official_test"
SAMPLES_REF_PATH = Path(__file__).resolve().parents[1] / "samples" / "mock_official_ref" / "submission.json"


def test_validator_accepts_reference_and_catches_invalid_rows():
    test_data = OfficialDataIO(test_dir=SAMPLES_TEST_DIR).load_all_test()
    ref = json.loads(SAMPLES_REF_PATH.read_text(encoding="utf-8-sig"))

    validator = OfficialSubmissionValidator()
    assert validator.validate(ref, test_data) == []

    bad = json.loads(json.dumps(ref))
    bad["task1"][0]["choose_id"] = "Z"
    bad["task1"][0]["ans_qa_words"] = {}
    bad["task2"][0]["flag"] = "1"
    bad["task3"][0]["answer"] = "not-a-list"
    bad["task4"][0]["answer"] = "E"

    errors = validator.validate(bad, test_data)
    assert any("choose_id" in e for e in errors)
    assert any("word keys mismatch" in e for e in errors)
    assert any("invalid flag" in e for e in errors)
    assert any("answer must be list" in e for e in errors)
    assert any("invalid answer" in e for e in errors)


def test_bad_case_recorder_and_summary(tmp_path):
    jsonl_path = tmp_path / "bad_cases.jsonl"
    recorder = BadCaseRecorder(jsonl_path)
    recorder.record("task2", 0, "EmptyAnswer", "Empty allusion explanation")
    recorder.record("task4", 1, "UnrepairedSchema", "Invalid choice")
    recorder.save()

    summary = summarize_bad_cases(jsonl_path)
    assert summary["total"] == 2
    assert summary["by_task"] == {"task2": 1, "task4": 1}
    assert summary["by_error_type"] == {"EmptyAnswer": 1, "UnrepairedSchema": 1}


def test_char_bleu4_and_evaluate_submission():
    assert char_bleu4("皎洁的月光", "皎洁的月光") == 1.0
    assert char_bleu4("皎洁的月光", "完全无关") < 0.3

    test_data = OfficialDataIO(test_dir=SAMPLES_TEST_DIR).load_all_test()
    ref = json.loads(SAMPLES_REF_PATH.read_text(encoding="utf-8-sig"))
    metrics = evaluate_submission(ref, ref, test_data=test_data)

    assert metrics["schema"]["valid"] is True
    assert metrics["task1"]["choose_accuracy"] == 1.0
    assert metrics["task2"]["flag_accuracy"] == 1.0
    assert metrics["task3"]["exact_match"] == 1.0
    assert metrics["task4"]["accuracy"] == 1.0


def test_run_official_submission_dry_run_on_samples(tmp_path):
    out_json = tmp_path / "submission.json"
    bad_jsonl = tmp_path / "bad_cases.jsonl"

    result = run_official_submission(
        test_dir=str(SAMPLES_TEST_DIR),
        train_dir="",
        output_path=str(out_json),
        bad_cases_path=str(bad_jsonl),
        dry_run=True,
    )

    assert result["errors"] == []
    assert out_json.exists()
    assert len(result["submission"]["task1"]) == 2
    assert len(result["submission"]["task4"]) == 2
