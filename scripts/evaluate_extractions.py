#!/usr/bin/env python3
r"""Evaluate extracted ethical metadata against the original Hugging Face Model Cards.

One evaluation workflow for both short and long Model Cards. This reproduces the
LLM-as-a-Judge *method*, not necessarily the historical November 2026 API outputs.

From the repository root (no API key needed for prepare, retry, or merge):

    python scripts/evaluate_extractions.py prepare
    python scripts/evaluate_extractions.py submit
    python scripts/evaluate_extractions.py status
    python scripts/evaluate_extractions.py collect

By default, preparation uses the 100 validation Model Cards and their Qwen outputs
under data/validation_sample/. To evaluate the full corpus, supply the original
Model Card snapshot and the published extraction dataset:

    python scripts/evaluate_extractions.py prepare \
        --cards /private/path/20k_model_cards_filtered_yaml.json \
        --metadata data/full_corpus/extracted_metadata.json \
        --run-dir evaluation_runs/full_corpus

"prepare" is entirely offline. "submit" is the ONLY command that creates paid
API batches. Large runs are split into multiple JSONL batch files automatically.

After an incomplete batch, reissue ONLY missing/invalid requests, retaining the
exact original prompts and model IDs:

    python scripts/evaluate_extractions.py retry \
        --source-run evaluation_runs/full_corpus \
        --run-dir evaluation_runs/retry_1
    python scripts/evaluate_extractions.py submit --run-dir evaluation_runs/retry_1
    python scripts/evaluate_extractions.py collect --run-dir evaluation_runs/retry_1
    python scripts/evaluate_extractions.py merge \
        --source-run evaluation_runs/full_corpus \
        --previous-run evaluation_runs/retry_1

Requirements for submit/status/collect: pip install openai
Set OPENAI_API_KEY in your environment; never put API keys in this repository.
Do not commit evaluation_runs/ or any raw API responses to the public repository.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CARDS = REPO_ROOT / "data/validation_sample/100_model_cards"
DEFAULT_METADATA = REPO_ROOT / "data/validation_sample/100_extracted_metadata"
DEFAULT_PROMPTS = REPO_ROOT / "prompts"
DEFAULT_RUN = REPO_ROOT / "evaluation_runs/main"
DEFAULT_MODEL = "gpt-6.1-terra"
CSV_COLUMNS = ("model_id", "metadata_type", "correct", "explanation")

# Explicitly preserve the 17 properties and their published ordering.
DIMENSIONS = {
    "Fairness_Bias_and_Societal_Impact": (
        "Bias_Description", "Affected_Groups", "Bias_Mitigation", "Fairness_Evaluation_Evidence"
    ),
    "Environmental_Sustainability": (
        "Carbon_Emissions", "Energy_Consumption", "Water_Consumption"
    ),
    "Explainability_and_Transparency": ("Explainability_Method", "Explanation_Scope"),
    "Privacy": (
        "Personal_Data_Usage", "Privacy_Preserving_Techniques", "Personal_Data_Governance"
    ),
    "Safety_and_Robustness": (
        "Known_Risks_and_Limitations", "Out_of_Scope_Uses", "Safety_Mitigations"
    ),
    "Accountability": ("Regulatory_Compliance", "Human_Oversight_Mechanism"),
}
FIELDS = tuple(f"{dim}.{field}" for dim, fields in DIMENSIONS.items() for field in fields)
assert len(FIELDS) == 17 and len(set(FIELDS)) == 17

# Observed misspellings from the original evaluation runs. Never guess other keys.
KNOWN_FIELD_TYPOS = {
    "Privacy.Personional_Data_Governance": "Privacy.Personal_Data_Governance",
    "Privacy.Personing_Data_Governance": "Privacy.Personal_Data_Governance",
    "Privacy.Personiq_Personal_Data_Governance": "Privacy.Personal_Data_Governance",
    "Privacy.Personinal_Data_Governance": "Privacy.Personal_Data_Governance",
    "Privacy.Personibility.Personal_Data_Governance": "Privacy.Personal_Data_Governance",
    "Privacy.Personary_Data_Governance": "Privacy.Personal_Data_Governance",
    "Privacy.Personivacy.Personal_Data_Governance": "Privacy.Personal_Data_Governance",
    "Privacy.Personive_Data_Governance": "Privacy.Personal_Data_Governance",
    "Privacy.Prerving_Techniques": "Privacy.Privacy_Preserving_Techniques",
}


def resolve_path(value: str | Path) -> Path:
    """Interpret CLI relative paths from the current working directory."""
    return Path(value).expanduser().resolve()


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8-sig") as stream:
        return json.load(stream)


def write_json(path: Path, content: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(content, stream, indent=2, ensure_ascii=False)
    temporary.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_empty_dir(path: Path) -> None:
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"Refusing to overwrite an existing run: {path}")
    path.mkdir(parents=True, exist_ok=True)


def load_documents(source: Path, suffix: str) -> dict[str, Any]:
    """Read an ID-to-document JSON mapping or recursively indexed individual files."""
    if source.is_file():
        if source.suffix.lower() != ".json":
            raise ValueError(f"Expected a JSON mapping or directory: {source}")
        content = read_json(source)
        if not isinstance(content, dict):
            raise ValueError(f"Expected a model_id -> value JSON object: {source}")
        return content
    if not source.is_dir():
        raise FileNotFoundError(f"Input not found: {source}")

    documents = {}
    for path in sorted(source.rglob(f"*{suffix}")):
        model_id = path.relative_to(source).with_suffix("").as_posix()
        if model_id in documents:
            raise ValueError(f"Duplicate model ID: {model_id}")
        documents[model_id] = (read_json(path) if suffix == ".json"
                               else path.read_text(encoding="utf-8-sig"))
    return documents


def validate_extracted_metadata(extracted: Any, model_id: str) -> None:
    if not isinstance(extracted, dict) or set(extracted) != set(DIMENSIONS):
        raise ValueError(f"Invalid ethical metadata dimensions: {model_id}")
    for dimension, props in DIMENSIONS.items():
        if not isinstance(extracted[dimension], dict) or set(extracted[dimension]) != set(props):
            raise ValueError(f"Invalid ethical metadata properties in {dimension}: {model_id}")


def load_prompts(prompt_dir: Path) -> tuple[str, str, str]:
    paths = (
        prompt_dir / "evaluation_prompt.txt",
        prompt_dir / "extraction_template.json",
        prompt_dir / "evaluation_template.json",
    )
    prompt, extraction, evaluation = (
        path.read_text(encoding="utf-8") for path in paths
    )
    if set(read_json(paths[2])) != set(FIELDS):
        raise ValueError("The evaluation template must contain precisely the 17 fields")
    if set(read_json(paths[1])) != set(DIMENSIONS):
        raise ValueError("The extraction template does not match the six dimensions")
    for placeholder in (
        "{template_json}", "{judge_template}",
        "{original_model_cards}", "{metadata_model_cards}",
    ):
        if prompt.count(placeholder) != 1:
            raise ValueError(f"Expected exactly one {placeholder} in evaluation_prompt.txt")
    return prompt, extraction, evaluation


def build_prompt(
    prompt: str, extraction_template: str, evaluation_template: str,
    card_text: str, extracted: dict[str, Any],
) -> str:
    values = {
        "{template_json}": extraction_template,
        "{judge_template}": evaluation_template,
        "{original_model_cards}": card_text,
        "{metadata_model_cards}": json.dumps(extracted, ensure_ascii=False, indent=2),
    }
    for placeholder, value in values.items():
        prompt = prompt.replace(placeholder, value)
    return prompt


def new_manifest(model: str) -> dict[str, Any]:
    return {"model": model, "endpoint": "/v1/responses", "batches": []}


class BatchWriter:
    """Keep every JSONL upload beneath the configured size and request limits."""

    def __init__(self, work_dir: Path, manifest: dict, max_requests: int, max_bytes: int):
        self.work_dir = work_dir
        self.manifest = manifest
        self.max_requests = max_requests
        self.max_bytes = max_bytes
        self.handle = None
        self.count = 0
        self.size = 0
        self.filename = ""

    def _open_next(self):
        index = len(self.manifest["batches"]) + 1
        self.filename = f"judge_requests_{index:04d}.jsonl"
        self.handle = (self.work_dir / self.filename).open("wb")
        self.count = self.size = 0

    def _close_current(self):
        if self.handle is not None:
            self.handle.close()
            self.manifest["batches"].append({
                "input_file": self.filename, "requests": self.count,
                "bytes": self.size,
                "sha256": sha256_file(self.work_dir / self.filename),
                "file_id": None, "batch_id": None,
            })
            self.handle = None

    def append(self, item: dict[str, Any]):
        line = (json.dumps(item, ensure_ascii=False) + "\n").encode("utf-8")
        if len(line) > self.max_bytes:
            raise ValueError(f"One evaluation request exceeds {self.max_bytes:,} bytes")
        if self.handle is None:
            self._open_next()
        elif self.count >= self.max_requests or self.size + len(line) > self.max_bytes:
            self._close_current()
            self._open_next()
        self.handle.write(line)
        self.count += 1
        self.size += len(line)

    def close(self):
        self._close_current()


def request_item(custom_id: str, model: str, prompt: str) -> dict[str, Any]:
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/responses",
        "body": {"model": model, "input": prompt},
    }


def prepare(args: argparse.Namespace) -> None:
    cards_path, metadata_path = resolve_path(args.cards), resolve_path(args.metadata)
    prompts_path, run_dir = resolve_path(args.prompt_dir), resolve_path(args.run_dir)
    prompt, extraction_template, evaluation_template = load_prompts(prompts_path)
    cards = load_documents(cards_path, ".md")
    metadata = load_documents(metadata_path, ".json")
    if not cards or not metadata:
        raise ValueError("No Model Cards or extracted metadata found")
    matches = sorted(set(cards) & set(metadata))
    if not matches:
        raise ValueError("No matching model IDs between the Model Cards and Qwen outputs")
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        matches = matches[:args.limit]

    create_empty_dir(run_dir)
    manifest = new_manifest(args.model)
    writer = BatchWriter(run_dir, manifest, args.max_requests, args.max_file_mb * 1024 * 1024)
    mapping = {}
    try:
        for index, model_id in enumerate(matches):
            card = cards[model_id]
            if not isinstance(card, str) or not card.strip():
                raise ValueError(f"Empty or invalid Model Card: {model_id}")
            extracted = metadata[model_id]
            validate_extracted_metadata(extracted, model_id)
            custom_id = f"model-{index:06d}"
            message = build_prompt(prompt, extraction_template, evaluation_template,
                                   card, extracted)
            writer.append(request_item(custom_id, args.model, message))
            mapping[custom_id] = model_id
    finally:
        writer.close()

    write_json(run_dir / "model_mapping.json", mapping)
    write_json(run_dir / "manifest.json", manifest)
    print(f"Prepared {len(mapping):,} evaluations in {len(manifest['batches'])} batch file(s).")
    print(f"Unmatched cards: {len(set(cards) - set(metadata)):,}; "
          f"unmatched Qwen outputs: {len(set(metadata) - set(cards)):,}.")
    print("No API requests have been sent.")


def load_run(run_dir: Path) -> tuple[dict, dict]:
    manifest = read_json(run_dir / "manifest.json")
    mapping = read_json(run_dir / "model_mapping.json")
    if not isinstance(manifest, dict) or not manifest.get("batches"):
        raise ValueError(f"Invalid/empty manifest: {run_dir}")
    if (not isinstance(mapping, dict) or len(set(mapping.values())) != len(mapping)):
        raise ValueError(f"Duplicate or invalid model IDs in {run_dir}")
    if sum(batch["requests"] for batch in manifest["batches"]) != len(mapping):
        raise ValueError("Manifest and model mapping are inconsistent")
    return manifest, mapping


def get_client():
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("Set OPENAI_API_KEY before submitting or retrieving API batches")
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Install the Python SDK: pip install openai") from exc
    return OpenAI()


def submit(args: argparse.Namespace) -> None:
    run_dir = resolve_path(args.run_dir)
    manifest, _ = load_run(run_dir)
    api = get_client()
    for index, record in enumerate(manifest["batches"], start=1):
        if record.get("batch_id"):
            print(f"Batch {index}: already submitted ({record['batch_id']}); skipping")
            continue
        path = run_dir / record["input_file"]
        if (path.stat().st_size != record["bytes"] or
                sha256_file(path) != record["sha256"]):
            raise ValueError(f"Batch input was modified after preparation: {path}")
        if not record.get("file_id"):
            with path.open("rb") as stream:
                uploaded = api.files.create(file=stream, purpose="batch")
            record["file_id"] = uploaded.id
            write_json(run_dir / "manifest.json", manifest)
        batch = api.batches.create(
            input_file_id=record["file_id"], endpoint=manifest["endpoint"],
            completion_window="24h",
        )
        record["batch_id"] = batch.id
        write_json(run_dir / "manifest.json", manifest)
        print(f"Submitted batch {index}/{len(manifest['batches'])}: {batch.id} ({batch.status})")


def status(args: argparse.Namespace) -> None:
    manifest, _ = load_run(resolve_path(args.run_dir))
    api = get_client()
    for index, record in enumerate(manifest["batches"], start=1):
        batch_id = record.get("batch_id")
        if not batch_id:
            print(f"Batch {index}: not submitted")
            continue
        batch = api.batches.retrieve(batch_id)
        counts = batch.request_counts
        progress = (f" completed={counts.completed}/{counts.total}, failed={counts.failed}"
                    if counts else "")
        print(f"Batch {index}: {batch.id} status={batch.status}{progress}")


def parse_judgment(value: Any) -> tuple[str, str]:
    if isinstance(value, dict):
        if set(value) != {"correct"}:
            raise ValueError("Judgment object must contain only 'correct'")
        value = value["correct"]
    if not isinstance(value, str):
        raise ValueError("Judgment must be a string or {'correct': string}")
    value = value.strip()
    if value.lower() in ("yes", "no"):
        return value.lower(), ""
    if value.lower().startswith("no:"):
        explanation = value.split(":", 1)[1].strip()
        return "no", explanation
    raise ValueError(f"Unsupported judgment value: {value!r} (expected yes/no)")


def normalize_judgments(answer: Any) -> tuple[list[tuple[str, str, str]], int]:
    if not isinstance(answer, dict):
        raise ValueError("The evaluator must return a JSON object")
    absent, extra = set(FIELDS) - set(answer), set(answer) - set(FIELDS)
    corrections = 0
    if len(absent) == len(extra) == 1:
        incorrect = next(iter(extra))
        expected = KNOWN_FIELD_TYPOS.get(incorrect)
        if expected is not None and absent == {expected}:
            answer[expected] = answer.pop(incorrect)
            corrections = 1
    if set(answer) != set(FIELDS):
        raise ValueError(f"Missing fields: {sorted(set(FIELDS) - set(answer))}; "
                         f"extra fields: {sorted(set(answer) - set(FIELDS))}")
    return [(field, *parse_judgment(answer[field])) for field in FIELDS], corrections


def output_text(response_body: dict) -> str:
    pieces = []
    for item in response_body.get("output", []):
        if item.get("type") == "message":
            pieces.extend(chunk["text"] for chunk in item.get("content", [])
                          if chunk.get("type") == "output_text")
    return "".join(pieces)


def collect(args: argparse.Namespace) -> None:
    run_dir = resolve_path(args.run_dir)
    manifest, mapping = load_run(run_dir)
    api = None if args.local else get_client()
    failures: list[str] = []
    valid: dict[str, list[dict]] = {}
    seen_custom_ids: set[str] = set()
    duplicate_custom_ids: set[str] = set()
    corrections = total_input = total_output = 0

    for index, batch_record in enumerate(manifest["batches"], start=1):
        results_path = run_dir / f"batch_results_{index:04d}.jsonl"
        errors_path = run_dir / f"batch_errors_{index:04d}.jsonl"
        if not results_path.exists() and not args.local:
            if not batch_record.get("batch_id"):
                failures.append(f"Batch {index} not submitted")
                continue
            batch = api.batches.retrieve(batch_record["batch_id"])
            if batch.status not in ("completed", "expired", "cancelled", "failed"):
                failures.append(f"Batch {index} not finished: {batch.status}")
                continue
            if batch.output_file_id:
                results_path.write_text(api.files.content(batch.output_file_id).text,
                                        encoding="utf-8")
            if batch.error_file_id:
                errors_path.write_text(api.files.content(batch.error_file_id).text,
                                       encoding="utf-8")
        if not results_path.exists():
            failures.append(f"No results file for batch {index}")
            continue
        if errors_path.exists() and errors_path.stat().st_size:
            failures.append(f"Batch {index} has API errors; see {errors_path.name}")

        for line_num, line in enumerate(results_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                result = json.loads(line)
                custom_id = result.get("custom_id")
                if custom_id not in mapping:
                    raise ValueError(f"Unknown custom_id: {custom_id}")
                if custom_id in seen_custom_ids:
                    duplicate_custom_ids.add(custom_id)
                    valid.pop(mapping[custom_id], None)
                    raise ValueError(f"Duplicate custom_id: {custom_id}")
                seen_custom_ids.add(custom_id)
                response = result.get("response") or {}
                if response.get("status_code") != 200:
                    raise ValueError(f"API error: {result.get('error') or response}")
                body = response.get("body") or {}
                if body.get("status") != "completed":
                    raise ValueError(f"Incomplete model response: {body.get('status')}")
                text = output_text(body)
                if not text:
                    raise ValueError("Missing/empty model output")
                normalized, fixes = normalize_judgments(json.loads(text))
                corrections += fixes
                model_id = mapping[custom_id]
                valid[model_id] = [dict(zip(CSV_COLUMNS, (model_id, *row)))
                                   for row in normalized]
                usage = body.get("usage") or {}
                total_input += usage.get("input_tokens", 0)
                total_output += usage.get("output_tokens", 0)
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                failures.append(f"{results_path.name}:{line_num}: {exc}")

    # Duplicate responses cannot be adjudicated safely: exclude those model IDs.
    for custom_id in duplicate_custom_ids:
        valid.pop(mapping[custom_id], None)

    csv_file = run_dir / f"all_results_judge_{manifest['model']}.csv"
    write_evaluations(csv_file, valid, list(mapping.values()))
    missing = set(mapping.values()) - set(valid)
    errors_file = run_dir / "validation_errors.txt"
    errors_file.write_text(
        "\n".join(failures + [f"Missing/invalid result: {item}"
                               for item in sorted(missing)]) + "\n", encoding="utf-8"
    )
    print(f"Validated {len(valid):,}/{len(mapping):,} models "
          f"({len(valid) * len(FIELDS):,} property judgments).")
    print(f"Saved: {csv_file}")
    print(f"Known key spelling corrections: {corrections}; "
          f"models pending/invalid: {len(missing):,}.")
    print(f"Input tokens: {total_input:,}; output tokens: {total_output:,}.")
    if failures or missing:
        print(f"Review issues: {errors_file}")


def write_evaluations(path: Path, grouped: dict[str, list[dict]], ordered_ids: list[str]):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for model_id in ordered_ids:
            if model_id not in grouped:
                continue
            rows = {r["metadata_type"]: r for r in grouped[model_id]}
            if set(rows) != set(FIELDS) or len(grouped[model_id]) != len(FIELDS):
                raise ValueError(f"Incomplete output for {model_id}")
            for field in FIELDS:
                writer.writerow(rows[field])


def validated_csv(path: Path) -> dict[str, list[dict]]:
    if not path.is_file():
        raise FileNotFoundError(f"Run collect first: {path}")
    grouped = {}
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != CSV_COLUMNS:
            raise ValueError(f"Unexpected CSV columns in {path}")
        for row in reader:
            if row["correct"] not in ("yes", "no"):
                raise ValueError(f"Invalid binary value in {path}")
            grouped.setdefault(row["model_id"], []).append(row)
    for model_id, rows in grouped.items():
        fields = [r["metadata_type"] for r in rows]
        if len(fields) != len(FIELDS) or set(fields) != set(FIELDS):
            raise ValueError(f"Incomplete/duplicate properties in {path}: {model_id}")
    return grouped


def combine_runs(main_run: Path, previous_runs: list[Path]):
    manifest, mapping = load_run(main_run)
    expected_ids = set(mapping.values())
    combined = {}
    for run_dir in [main_run, *previous_runs]:
        current_manifest, current_mapping = load_run(run_dir)
        if current_manifest["model"] != manifest["model"]:
            raise ValueError(f"Different evaluation models in {run_dir}")
        records = validated_csv(run_dir / f"all_results_judge_{manifest['model']}.csv")
        if not set(records).issubset(set(current_mapping.values())):
            raise ValueError(f"Unexpected CSV model IDs in {run_dir}")
        if not set(records).issubset(expected_ids):
            raise ValueError(f"Retry has models not present in original run: {run_dir}")
        repeated = set(records) & set(combined)
        if repeated:
            raise ValueError(f"Overlapping validated model IDs across runs: {sorted(repeated)[:3]}")
        combined.update(records)
    return manifest, mapping, combined


def retry(args: argparse.Namespace) -> None:
    source_run = resolve_path(args.source_run)
    run_dir = resolve_path(args.run_dir)
    prior_runs = [resolve_path(item) for item in args.previous_run]
    if run_dir in [source_run, *prior_runs]:
        raise ValueError("Choose a new --run-dir for retries")
    manifest, mapping, combined = combine_runs(source_run, prior_runs)
    missing = set(mapping.values()) - set(combined)
    if not missing:
        print("All original evaluations are valid; no retry is needed.")
        return
    create_empty_dir(run_dir)
    original_requests = {}
    for batch in manifest["batches"]:
        for line in (source_run / batch["input_file"]).read_text(encoding="utf-8").splitlines():
            if line.strip():
                request = json.loads(line)
                custom_id = request["custom_id"]
                if custom_id in original_requests:
                    raise ValueError(f"Duplicate original request: {custom_id}")
                original_requests[custom_id] = request
    if set(original_requests) != set(mapping):
        raise ValueError("Original request files do not match model mapping")

    retry_manifest = new_manifest(manifest["model"])
    writer = BatchWriter(run_dir, retry_manifest, args.max_requests,
                         args.max_file_mb * 1024 * 1024)
    new_mapping = {}
    try:
        for custom_id, model_id in mapping.items():
            if model_id in missing:
                writer.append(original_requests[custom_id])
                new_mapping[custom_id] = model_id
    finally:
        writer.close()
    write_json(run_dir / "manifest.json", retry_manifest)
    write_json(run_dir / "model_mapping.json", new_mapping)
    print(f"Prepared {len(new_mapping):,} missing/invalid evaluations for retry.")
    print("The original requests were reused without changing the prompt. No API calls made.")


def merge(args: argparse.Namespace) -> None:
    source_run = resolve_path(args.source_run)
    previous_runs = [resolve_path(item) for item in args.previous_run]
    manifest, mapping, combined = combine_runs(source_run, previous_runs)
    missing = set(mapping.values()) - set(combined)
    if missing:
        raise ValueError(f"Cannot merge an incomplete evaluation: {len(missing):,} models pending")
    output = (resolve_path(args.output) if args.output
              else source_run / f"all_results_merged_{manifest['model']}.csv")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite merged data: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_evaluations(output, combined, list(mapping.values()))
    print(f"Merged {len(combined):,} models / {len(combined) * len(FIELDS):,} judgments: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "submit", "status", "collect", "retry", "merge"):
        sub = commands.add_parser(name)
        if name in ("prepare", "submit", "status", "collect", "retry"):
            sub.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
        if name in ("prepare", "retry"):
            sub.add_argument("--max-requests", type=int, default=1000,
                             help="Maximum requests per JSONL batch (default: 1000)")
            sub.add_argument("--max-file-mb", type=int, default=100,
                             help="Maximum JSONL batch size in MiB (default: 100)")
        if name == "prepare":
            sub.add_argument("--cards", type=Path, default=DEFAULT_CARDS,
                             help="Directory of .md files or JSON mapping model_id -> card text")
            sub.add_argument("--metadata", type=Path, default=DEFAULT_METADATA,
                             help="Directory of .json Qwen outputs or consolidated JSON mapping")
            sub.add_argument("--prompt-dir", type=Path, default=DEFAULT_PROMPTS)
            sub.add_argument("--model", default=DEFAULT_MODEL)
            sub.add_argument("--limit", type=int, default=None)
        if name == "collect":
            sub.add_argument("--local", action="store_true",
                             help="Parse already downloaded batch_results_*.jsonl without the API")
        if name in ("retry", "merge"):
            sub.add_argument("--source-run", type=Path, default=DEFAULT_RUN,
                             help="Original evaluation run directory")
            sub.add_argument("--previous-run", type=Path, action="append", default=[],
                             help="Additional completed retry run; repeat as needed")
        if name == "merge":
            sub.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if hasattr(args, "max_requests") and (args.max_requests <= 0 or args.max_file_mb <= 0):
        parser.error("--max-requests and --max-file-mb must be positive")
    commands_to_functions = {
        "prepare": prepare, "submit": submit, "status": status,
        "collect": collect, "retry": retry, "merge": merge,
    }
    commands_to_functions[args.command](args)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"Error: {exc}") from exc
