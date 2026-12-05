# CCPA2026 Classical Poetry Understanding & Reasoning Evaluation Pipeline

Official evaluation & submission pipeline for the **CCL 2026 / Tianchi CCPA2026 Classical Poetry Understanding & Reasoning** competition (`ccl2026-poetry-eval`).

---

## Architecture

```mermaid
flowchart LR
    D[Official Test Data<br/>task1..task4 JSON] --> IO[OfficialDataIO]
    IO --> P[PoetryEvalPipeline<br/>Evoker / Parser / Critic / Umpire]
    P --> A[OfficialAdapters<br/>Task Schema Normalization]
    A --> V{OfficialSubmissionValidator}
    V -- Invalid --> R[5-Round Schema Repair Loop]
    R --> V
    V -- Valid --> OUT[submission.json]
    V -- Unresolved / Warnings --> BC[BadCaseRecorder<br/>bad_cases.jsonl]
    OUT --> EV[Evaluator<br/>Accuracy / Char-BLEU-4 / Optional BERTScore]
```

## Highlights

- **4-Track Task Support**: Handles word/sentence glossing & emotion classification (`task1`), allusion flag & explanation (`task2`), analogy/verse completion arrays (`task3`), and critical multiple-choice (`task4`).
- **Multi-Agent Inference Matrix**: Coordinates `Evoker`, `Parser`, `Critic`, and `Umpire` agents with OpenAI-compatible local/remote LLMs (e.g., Qwen 9B via Ollama) or deterministic `--dry-run` mode.
- **Strict JSON Schema Validation & Repair Loop**: Validates every output row against official task schemas (`OfficialSubmissionValidator`) and runs a multi-round deterministic repair loop before falling back safely.
- **Bad-Case Telemetry & Evaluation**: Records structured JSONL bad cases (`BadCaseRecorder`) and computes per-task Accuracy, character-level BLEU-4, and optional BERTScore via `evaluate.py`.

## Quick Start

```bash
cd ccl2026-poetry-eval
pip install -r requirements.txt

# 1. Dry-run on bundled public-domain poetry samples (no API key required)
python run_submission.py --dry-run

# 2. Evaluate generated submission against bundled reference answers
python evaluate.py \
  --submission outputs/submission.json \
  --ref-dir samples/mock_official_ref \
  --test-dir samples/mock_official_test \
  --bad-cases outputs/bad_cases.jsonl

# 3. Run unit & integration tests
python -m pytest -v
```
