# ccl2026-poetry-eval

Multi-agent inference, strict JSON schema validation/repair, bad-case telemetry, and evaluation pipeline for **CCPA2026 Classical Poetry Understanding & Reasoning**.

## Architecture

```mermaid
flowchart LR
    D[task1..task4 JSON] --> IO[OfficialDataIO]
    IO --> P[Evoker / Parser / Critic / Umpire]
    P --> A[OfficialAdapters]
    A --> V{OfficialSubmissionValidator}
    V -- Fail --> R[5-Round Repair Loop]
    R --> V
    V -- Pass --> SUB[submission.json]
    V -- Warnings/Errors --> BC[bad_cases.jsonl]
    SUB --> EV[evaluate.py<br/>Accuracy / Char-BLEU-4 / Optional BERTScore]
```

## Layout

- `src/config.py`, `src/llm_client.py`: OpenAI-compatible & Ollama client configuration
- `src/agents.py`, `src/tools.py`, `src/prompts.py`, `src/pipeline.py`: Multi-agent reasoning & task track dispatch
- `src/official_data.py`, `src/official_schema.py`, `src/official_pipeline.py`: Official data IO, adapters, schema validator, and 5-round repair loop
- `src/bad_cases.py`, `src/evaluator.py`: JSONL bad-case recording, Accuracy, char-level BLEU-4, optional BERTScore
- `samples/mock_official_test/`, `samples/mock_official_ref/`: Bundled standalone public-domain demo data
- `run_submission.py`, `evaluate.py`, `tests/`: Submission CLI, evaluation CLI, and pytest suite

## Quick Start

```bash
pip install -r requirements.txt

# Dry-run (uses bundled samples automatically if CCPA2026-test_data is absent)
python run_submission.py --dry-run

# Evaluate against bundled reference answers
python evaluate.py --submission outputs/submission.json --ref-dir samples/mock_official_ref --test-dir samples/mock_official_test --bad-cases outputs/bad_cases.jsonl

# Run tests
python -m pytest -v
```

For local Qwen 9B / OpenAI-compatible inference:

```bash
set OPENAI_API_KEY=ollama
set OPENAI_BASE_URL=http://127.0.0.1:11434/v1
set OPENAI_MODEL=qwen3.5:9b
python run_submission.py --output outputs/submission_final.json
```
