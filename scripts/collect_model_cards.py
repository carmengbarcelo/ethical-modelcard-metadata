"""Collect Model Cards for the most downloaded models on Hugging Face.

This script reproduces the *collection procedure*, not the historical dataset.
A fresh query selects the most downloaded models at the time it is run;
therefore, it will not necessarily reproduce the 6 November 2026 snapshot.

Run from the repository root:
    pip install huggingface_hub pandas tqdm
    python scripts/collect_model_cards.py

For a small test:
    python scripts/collect_model_cards.py --limit 10 --output-dir test_collection

The output directory contains:
    selected_models.json          Model selection, reused on subsequent runs
    top20000_models_metadata.csv   Model metadata and download status
    top20000_model_cards.json      Mapping from model IDs to README.md contents

Do not commit the full downloaded Model Cards to the public repository without
checking the applicable redistribution terms. The outputs may be large.
"""

import argparse
import inspect
import json
import random
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download, list_models
from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError, LocalEntryNotFoundError
from tqdm.auto import tqdm


# Collection settings, matching the original script unless explicitly overridden.
DEFAULT_LIMIT = 20000
DEFAULT_WORKERS = 3
DEFAULT_CHECKPOINT_EVERY = 250
DEFAULT_REQUEST_INTERVAL = 1.0
DEFAULT_MAX_RETRIES = 5


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument("--output-dir", type=Path, default=Path("top20000_huggingface"))
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--checkpoint-every", type=int, default=DEFAULT_CHECKPOINT_EVERY)
    parser.add_argument("--request-interval", type=float, default=DEFAULT_REQUEST_INTERVAL)
    parser.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    args = parser.parse_args()

    if min(args.limit, args.workers, args.checkpoint_every, args.max_retries) < 1:
        parser.error("--limit, --workers, --checkpoint-every, and --max-retries must be positive")
    if args.request_interval < 0:
        parser.error("--request-interval must be non-negative")
    return args


def write_json_atomic(path, data, *, indent=None):
    """Avoid leaving a partially written JSON file if a save is interrupted."""
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=indent)
    temporary.replace(path)


def load_json(path, default):
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def select_models(catalog_file, limit):
    """Reuse a saved catalog so restarting does not change model selection."""
    if catalog_file.exists():
        catalog = load_json(catalog_file, [])
        print(f"Loaded saved model selection: {len(catalog):,} models.")
        if len(catalog) != limit:
            print("Note: --limit is ignored because a saved selection already exists.")
    else:
        print(f"Selecting the {limit:,} most downloaded models on Hugging Face...")
        options = {"sort": "downloads", "limit": limit, "full": True}
        # Older huggingface_hub versions accepted 'direction'; newer ones
        # already return downloads in descending order and removed that argument.
        if "direction" in inspect.signature(list_models).parameters:
            options["direction"] = -1
        models = list(list_models(**options))
        catalog = []
        for rank, model in enumerate(models, start=1):
            created_at = getattr(model, "created_at", None)
            last_modified = getattr(model, "last_modified", None)
            catalog.append({
                "rank": rank,
                "model_id": model.id,
                "author": getattr(model, "author", None),
                "created_at": created_at.isoformat() if created_at else None,
                "last_modified": last_modified.isoformat() if last_modified else None,
                "downloads": getattr(model, "downloads", None),
                "likes": getattr(model, "likes", None),
                "library_name": getattr(model, "library_name", None),
                "tags": ", ".join(getattr(model, "tags", []) or []),
                "pipeline_tag": getattr(model, "pipeline_tag", None),
            })
        write_json_atomic(catalog_file, catalog, indent=2)
        print("Model selection saved.")

    ids = [row.get("model_id") for row in catalog]
    if not ids or any(not isinstance(model_id, str) or not model_id for model_id in ids):
        raise ValueError(f"Invalid or empty model selection: {catalog_file}")
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate model identifiers in: {catalog_file}")
    return catalog


def load_previous_records(metadata_file):
    if not metadata_file.exists():
        return {}
    previous = pd.read_csv(metadata_file, dtype={"model_id": str}).fillna("")
    if "model_id" not in previous.columns:
        raise ValueError(f"Missing model_id column in {metadata_file}")
    return {row["model_id"]: row for row in previous.to_dict("records")}


def is_false(value):
    return str(value).strip().lower() in ("false", "0")


def restore_completed_records(catalog, records, model_cards):
    """Recover from checkpoints, including a JSON saved before its CSV."""
    pending = []
    for model in catalog:
        model_id = model["model_id"]
        previous = records.get(model_id, {})
        status = str(previous.get("download_status", "")).strip().lower()
        message = str(previous.get("error_message", ""))
        content = model_cards.get(model_id)

        if isinstance(content, str) and content.strip():
            # Existing content is authoritative even if the CSV checkpoint lags.
            records[model_id] = {
                "has_card": True,
                "card_length": len(content),
                "download_status": "success",
                "error_message": "",
            }
        elif status == "not_found" or (status == "error" and "Entry Not Found" in message):
            # Recognize missing READMEs from either this script or the legacy one.
            records[model_id] = {
                "has_card": False,
                "card_length": 0,
                "download_status": "not_found",
                "error_message": message,
            }
        elif status == "success" and is_false(previous.get("has_card", "")):
            # Successfully fetched an empty README.
            records[model_id] = {
                "has_card": False,
                "card_length": 0,
                "download_status": "success",
                "error_message": "",
            }
        else:
            pending.append(model_id)
    return pending


class RequestLimiter:
    """Space HTTP requests across the download threads."""

    def __init__(self, interval):
        self.interval = interval
        self.lock = threading.Lock()
        self.next_request_time = 0.0

    def wait(self):
        with self.lock:
            wait_seconds = max(0.0, self.next_request_time - time.monotonic())
            if wait_seconds:
                time.sleep(wait_seconds)
            self.next_request_time = time.monotonic() + self.interval


def download_model_card(model_id, limiter, max_retries):
    """Fetch one README, distinguishing missing files from download errors."""
    for attempt in range(max_retries):
        limiter.wait()
        try:
            readme_path = hf_hub_download(repo_id=model_id, filename="README.md")
            content = Path(readme_path).read_text(encoding="utf-8").strip()
            return {
                "has_card": bool(content),
                "card_length": len(content),
                "download_status": "success",
                "error_message": "",
            }, (content or None)

        except EntryNotFoundError as error:
            # Missing remote README != unavailable network/cache.
            # A local cache miss must remain retryable on the next run.
            status = "error" if isinstance(error, LocalEntryNotFoundError) else "not_found"
            return {
                "has_card": False,
                "card_length": 0,
                "download_status": status,
                "error_message": str(error),
            }, None

        except HfHubHTTPError as error:
            response = getattr(error, "response", None)
            status_code = getattr(response, "status_code", None)
            retryable = status_code in (408, 429, 500, 502, 503, 504)
            if retryable and attempt + 1 < max_retries:
                retry_after = response.headers.get("Retry-After") if response is not None else None
                try:
                    delay = max(1.0, float(retry_after)) if status_code == 429 else None
                except (TypeError, ValueError):
                    delay = None
                if delay is None:
                    delay = min(30 * (2 ** attempt), 300) + random.uniform(0, 3)
                print(f"Retrying {model_id} after HTTP {status_code} in {delay:.1f}s")
                time.sleep(delay)
                continue
            message = str(error)

        except Exception as error:
            message = f"{type(error).__name__}: {error}"

        return {
            "has_card": False,
            "card_length": 0,
            "download_status": "error",
            "error_message": message,
        }, None

    raise RuntimeError("Unexpected retry loop termination")


def save_results(catalog, records, model_cards, metadata_file, cards_file):
    """Write the text first so the CSV cannot claim an unsaved successful card."""
    write_json_atomic(cards_file, model_cards)
    rows = []
    for model in catalog:
        result = records.get(model["model_id"], {})
        rows.append({
            **model,
            "has_card": result.get("has_card", ""),
            "card_length": result.get("card_length", ""),
            "download_status": result.get("download_status", "pending"),
            "error_message": result.get("error_message", ""),
        })
    temporary = metadata_file.with_name(metadata_file.name + ".tmp")
    pd.DataFrame(rows).to_csv(temporary, index=False, encoding="utf-8-sig")
    temporary.replace(metadata_file)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    catalog_file = args.output_dir / "selected_models.json"
    metadata_file = args.output_dir / "top20000_models_metadata.csv"
    cards_file = args.output_dir / "top20000_model_cards.json"

    catalog = select_models(catalog_file, args.limit)
    model_cards = load_json(cards_file, {})
    if not isinstance(model_cards, dict):
        raise ValueError(f"Expected a JSON object in {cards_file}")
    records = load_previous_records(metadata_file)
    pending = restore_completed_records(catalog, records, model_cards)

    print(f"Total models: {len(catalog):,}")
    print(f"Already completed: {len(catalog) - len(pending):,}")
    print(f"Pending downloads: {len(pending):,}")

    processed = 0
    limiter = RequestLimiter(args.request_interval)
    executor = ThreadPoolExecutor(max_workers=args.workers)
    futures = {}
    try:
        futures = {
            executor.submit(download_model_card, model_id, limiter, args.max_retries): model_id
            for model_id in pending
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="Downloading Model Cards"):
            model_id = futures[future]
            try:
                result, content = future.result()
            except Exception as error:
                result = {
                    "has_card": False,
                    "card_length": 0,
                    "download_status": "error",
                    "error_message": f"{type(error).__name__}: {error}",
                }
                content = None

            records[model_id] = result
            if content is not None:
                model_cards[model_id] = content
            else:
                model_cards.pop(model_id, None)

            processed += 1
            if processed % args.checkpoint_every == 0:
                save_results(catalog, records, model_cards, metadata_file, cards_file)
                print(f"Checkpoint saved: {processed:,}/{len(pending):,}")
    except KeyboardInterrupt:
        print("Download interrupted; saving completed results.")
    finally:
        # Do not block on every queued download when interrupted.
        executor.shutdown(wait=False, cancel_futures=True)
        save_results(catalog, records, model_cards, metadata_file, cards_file)

    statuses = Counter(records.get(model["model_id"], {}).get("download_status", "pending") for model in catalog)
    print(f"Successful downloads: {statuses['success']:,}")
    print(f"Missing README files: {statuses['not_found']:,}")
    print(f"Download errors (retry on next run): {statuses['error']:,}")
    print(f"Model Cards saved: {len(model_cards):,}")
    print(f"Finished: {datetime.now(timezone.utc).isoformat()}")
    print(f"Metadata: {metadata_file}")
    print(f"Model Cards: {cards_file}")


if __name__ == "__main__":
    main()
