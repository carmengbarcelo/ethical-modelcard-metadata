r"""Extract ethical metadata from Hugging Face Model Cards using Qwen3.5-27B.

This script combines the historical extraction pipelines:
- Short Model Cards: one-pass extraction; if necessary, split by lines.
- Long Model Cards: structure-aware chunking with overlapping context and
  resumable checkpoints for individual chunks.

Both modes use the SAME extraction prompt, 17-property schema, model, and
8,000-token input budget. The input limit includes the chat template, prompt,
JSON schema, model ID, and Model Card text.

Run from the repository root, after running notebooks/model_cards_preprocessing.ipynb:

    python scripts/extract_ethical_metadata.py --limit 5

To reproduce the historical short/long processing separately:

    python scripts/extract_ethical_metadata.py \
        --input top20000_huggingface/subsets/10k_model_cards_short.json \
        --output top20000_huggingface/extractions_short --mode short

    python scripts/extract_ethical_metadata.py \
        --input top20000_huggingface/subsets/10k_model_cards_long.json \
        --output top20000_huggingface/extractions_long --mode long

Requirements for inference: PyTorch, Transformers with Qwen3.5 support,
Accelerate, tqdm, CUDA-capable GPUs with BF16 support and sufficient memory.
No API calls are made. This script runs the model locally on GPUs.

Outputs are intentionally kept outside data/full_corpus/ to avoid overwriting
published results. Ignore top20000_huggingface/ in Git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from bisect import bisect_right
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = PROJECT_ROOT / "top20000_huggingface" / "subsets" / "20k_model_cards_filtered_yaml.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "top20000_huggingface" / "extractions"
PROMPTS_DIR = PROJECT_ROOT / "prompts"
DEFAULT_MODEL = "Qwen/Qwen3.5-27B"
DEFAULT_MAX_MEMORY = "36GiB,38GiB"  # Original two-GPU configuration on Lamarr.


def load_prompt(prompts_dir: Path = PROMPTS_DIR) -> tuple[str, str, dict[str, Any]]:
    """Load the unchanged extraction prompt and the revised 17-field schema."""
    prompt_path = prompts_dir / "extraction_prompt.txt"
    template_path = prompts_dir / "extraction_template.json"
    prompt = prompt_path.read_text(encoding="utf-8")
    template = template_path.read_text(encoding="utf-8")
    schema = json.loads(template)

    if not isinstance(schema, dict) or not all(isinstance(v, dict) for v in schema.values()):
        raise ValueError("The extraction template must contain dimensions with properties.")
    if sum(len(fields) for fields in schema.values()) != 17:
        raise ValueError("The extraction template must contain exactly 17 properties.")
    for placeholder in ("{template_json}", "{model_cards_filtered}"):
        if prompt.count(placeholder) != 1:
            raise ValueError(f"Expected exactly one {placeholder} placeholder in the prompt.")

    return prompt, template, schema


def build_prompt(prompt: str, template: str, model_id: str, card_text: str) -> str:
    """Replace only the original named placeholders (without formatting JSON braces)."""
    return prompt.replace("{template_json}", template).replace(
        "{model_cards_filtered}", f"{model_id}\n{card_text}"
    )


def load_model(model_name: str, gpu_memory: str):
    """Load Qwen onto GPUs, preserving the original BF16 two-GPU setup by default."""
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run extraction on a GPU compute node.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The available CUDA hardware does not support BF16.")

    memory_limits = [value.strip() for value in gpu_memory.split(",") if value.strip()]
    if not memory_limits:
        raise ValueError("--gpu-memory must contain at least one memory limit.")
    if torch.cuda.device_count() < len(memory_limits):
        raise RuntimeError(
            f"Configured {len(memory_limits)} GPUs but only "
            f"{torch.cuda.device_count()} CUDA GPUs are visible. "
            "Adjust --gpu-memory for your allocated hardware."
        )
    max_memory = {index: amount for index, amount in enumerate(memory_limits)}

    for index in range(torch.cuda.device_count()):
        print(f"GPU {index}: {torch.cuda.get_device_name(index)}")
    print(f"Loading {model_name} (BF16; memory limits: {max_memory})...")

    processor = AutoProcessor.from_pretrained(model_name)
    model = AutoModelForMultimodalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory=max_memory,
    )
    model.eval()

    device_map = getattr(model, "hf_device_map", None)
    print(f"Device map: {device_map}")
    if device_map and any(
        str(device).lower().startswith(("cpu", "disk")) for device in device_map.values()
    ):
        raise RuntimeError("The model was partially offloaded to CPU/disk; more GPU memory is needed.")
    if str(model.device).startswith("cpu"):
        raise RuntimeError("Model inputs would be placed on CPU; check the device map.")

    return processor, model


def parse_json(response: str) -> dict[str, Any]:
    """Parse a JSON object, tolerating fences or incidental surrounding text."""
    text = response.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        result = None
        for index, char in enumerate(text):
            if char != "{":
                continue
            try:
                candidate, _ = decoder.raw_decode(text[index:])
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, dict):
                result = candidate
                break
        if result is None:
            raise ValueError("No valid JSON object found in the model response")

    if not isinstance(result, dict):
        raise ValueError("The model response must contain a JSON object")
    return result


def validate_extraction(result: dict[str, Any], schema: dict[str, Any]) -> None:
    """Reject incomplete, renamed or incorrectly typed ethical metadata."""
    if not isinstance(result, dict) or set(result) != set(schema):
        raise ValueError(
            f"Unexpected dimensions: missing={sorted(set(schema) - set(result))}, "
            f"extra={sorted(set(result) - set(schema))}"
        )
    for dimension, expected_fields in schema.items():
        found = result[dimension]
        if not isinstance(found, dict) or set(found) != set(expected_fields):
            found_keys = set(found) if isinstance(found, dict) else set()
            raise ValueError(
                f"Invalid properties in {dimension}: "
                f"missing={sorted(set(expected_fields) - found_keys)}, "
                f"extra={sorted(found_keys - set(expected_fields))}"
            )
        for property_name, value in found.items():
            if not isinstance(value, str) and not (
                isinstance(value, list) and value and all(isinstance(item, str) for item in value)
            ):
                raise ValueError(f"Invalid value type for {dimension}.{property_name}")


def extract_metadata(processor, model, prompt_text: str, max_new_tokens: int):
    """Run deterministic generation with thinking disabled, as in the original code."""
    import torch

    messages = [{"role": "user", "content": prompt_text}]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    prompt_length = inputs["input_ids"].shape[-1]
    answer = processor.decode(generated[0][prompt_length:], skip_special_tokens=True)
    return parse_json(answer)


def count_tokens(processor, prompt_text: str) -> int:
    """Count actual chat-template input tokens, including prompt and schema."""
    inputs = processor.apply_chat_template(
        [{"role": "user", "content": prompt_text}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    )
    return inputs["input_ids"].shape[-1]


def split_by_lines(fits, card_text: str) -> list[str]:
    """Original short-card fallback: largest possible complete lines, then characters."""
    lines = card_text.splitlines(keepends=True)
    chunks: list[str] = []
    position = 0

    while position < len(lines):
        left, right, best = position + 1, len(lines), position
        while left <= right:
            middle = (left + right) // 2
            if fits("".join(lines[position:middle])):
                best, left = middle, middle + 1
            else:
                right = middle - 1
        if best > position:
            chunks.append("".join(lines[position:best]))
            position = best
            continue

        line = lines[position]
        left, right, best_chars = 1, len(line), 0
        while left <= right:
            middle = (left + right) // 2
            if fits(line[:middle]):
                best_chars, left = middle, middle + 1
            else:
                right = middle - 1
        if best_chars == 0:
            raise ValueError("The prompt alone exceeds the input token limit")
        chunks.append(line[:best_chars])
        lines[position] = line[best_chars:]
        if not lines[position]:
            position += 1

    if "".join(chunks) != card_text or not all(fits(chunk) for chunk in chunks):
        raise RuntimeError("Line chunking lost text or exceeded the token budget")
    return chunks


def split_by_structure(fits, card_text: str) -> list[str]:
    """Original LONG-v2: prefer headings/paragraphs and carry local context."""
    headings = list(re.finditer(r"(?m)^#{1,6}[ \t]+[^\n]*", card_text))
    heading_positions = [match.start() for match in headings]

    cut_options = [
        (heading_positions, 0.60),
        ([m.end() for m in re.finditer(r"\n[ \t]*\n+", card_text)], 0.75),
        ([m.end() for m in re.finditer(r"\n", card_text)], 0.85),
        ([m.end() for m in re.finditer(r"(?<=[.!?])[ \t]+", card_text)], 0.90),
        ([m.end() for m in re.finditer(r"[ \t]+", card_text)], 0.95),
    ]

    chunks: list[str] = []
    original_parts: list[str] = []
    start = 0

    while start < len(card_text):
        heading_index = bisect_right(heading_positions, start) - 1
        prefix = ""
        if start > 0 and (
            heading_index < 0 or heading_positions[heading_index] != start
        ):
            if heading_index >= 0:
                heading = headings[heading_index]
                prefix = heading.group(0) + "\n"
                tail_start = max(heading.end(), start - 650)
            else:
                tail_start = max(0, start - 650)
            tail = card_text[tail_start:start]
            if tail_start > 0 and tail and not card_text[tail_start - 1].isspace():
                whitespace = re.search(r"\s", tail)
                if whitespace:
                    tail = tail[whitespace.end():]
            if tail:
                prefix += tail + "\n\n"

        if prefix and not fits(prefix + card_text[start:start + 1]):
            prefix = ""
        if not fits(prefix + card_text[start:start + 1]):
            raise ValueError("The prompt alone exceeds the input token limit")

        remaining = len(card_text) - start
        good, probe = 1, 2
        while probe <= remaining and fits(prefix + card_text[start:start + probe]):
            good, probe = probe, probe * 2

        if probe > remaining and fits(prefix + card_text[start:]):
            end = len(card_text)
        else:
            low, high = good + 1, min(probe, remaining)
            while low <= high:
                middle = (low + high) // 2
                if fits(prefix + card_text[start:start + middle]):
                    good, low = middle, middle + 1
                else:
                    high = middle - 1
            end = start + good

        if end < len(card_text):
            for positions, min_fraction in cut_options:
                index = bisect_right(positions, end) - 1
                if (
                    index >= 0
                    and positions[index] > start
                    and positions[index] >= start + int((end - start) * min_fraction)
                ):
                    end = positions[index]
                    break

        core = card_text[start:end]
        chunks.append(prefix + core)
        original_parts.append(core)
        if not fits(chunks[-1]):
            raise RuntimeError("A structured chunk exceeds the token limit")
        start = end

    if "".join(original_parts) != card_text:
        raise RuntimeError("Structured chunking lost part of the original Model Card")
    return chunks


def split_model_card(
    processor,
    prompt: str,
    template: str,
    model_id: str,
    card_text: str,
    max_input_tokens: int,
    mode: str = "auto",
) -> list[str]:
    """One pass if it fits; use the requested historical chunking if not."""
    if not card_text:
        raise ValueError(f"Empty Model Card: {model_id}")

    def fits(text: str) -> bool:
        return count_tokens(
            processor, build_prompt(prompt, template, model_id, text)
        ) <= max_input_tokens

    if fits(card_text):
        return [card_text]
    if not fits(""):
        raise ValueError("Prompt and template alone exceed the input token limit")
    if mode == "short":
        return split_by_lines(fits, card_text)
    if mode in ("auto", "long"):
        return split_by_structure(fits, card_text)
    raise ValueError(f"Unknown chunking mode: {mode}")


def merge_values(old: Any, new: Any) -> Any:
    """Original generic merge: ignore missing values; retain distinct observations."""
    if new is None or new == "Not provided" or new == ["Not provided"]:
        return old
    if old is None or old == "Not provided" or old == ["Not provided"]:
        return new
    if isinstance(old, dict) and isinstance(new, dict):
        merged = old.copy()
        for key, value in new.items():
            merged[key] = merge_values(merged.get(key), value)
        return merged
    previous = old if isinstance(old, list) else [old]
    incoming = new if isinstance(new, list) else [new]
    unique = []
    for value in previous + incoming:
        if value is not None and value != "Not provided" and value not in unique:
            unique.append(value)
    return unique[0] if len(unique) == 1 else unique or "Not provided"


def atomic_json(path: Path, value: Any) -> None:
    """Avoid corrupting finished results or checkpoints on interruption."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
    temporary.replace(path)


def model_output_path(output_dir: Path, model_id: str) -> Path:
    """Follow the original owner/model naming without permitting path traversal."""
    parts = model_id.split("/", 1)
    owner, name = (parts[0], parts[1]) if len(parts) == 2 else ("unknown", parts[0])
    if not owner or not name or any(
        part in ("", ".", "..") for part in model_id.replace("\\", "/").split("/")
    ):
        raise ValueError(f"Invalid model ID: {model_id!r}")
    return output_dir / owner / f"{name.replace('/', '_')}.json"


def valid_saved_result(path: Path, model_id: str, schema: dict[str, Any]) -> bool:
    if not path.is_file():
        return False
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("model_id") != model_id or "error" in result:
            return False
        validate_extraction({key: value for key, value in result.items() if key != "model_id"}, schema)
        return True
    except (OSError, ValueError, TypeError, AttributeError):
        return False


def process_cards(args, processor, model, prompt: str, template: str, schema: dict[str, Any]):
    """Process selected cards, resume completed models and checkpoint long chunks."""
    from tqdm import tqdm

    with args.input.open("r", encoding="utf-8") as handle:
        model_cards = json.load(handle)
    if not isinstance(model_cards, dict) or any(
        not isinstance(key, str) or not isinstance(value, str)
        for key, value in model_cards.items()
    ):
        raise ValueError("Input must be a JSON object mapping model IDs to text")

    items = list(model_cards.items())
    if args.limit is not None:
        items = items[:args.limit]
    checkpoint_root = args.output.parent / f"{args.output.name}_checkpoints"

    counters = {"success": 0, "skipped": 0, "failed": 0}
    for model_id, card_text in tqdm(items, desc="Extracting ethical metadata"):
        output_path = model_output_path(args.output, model_id)
        if not args.overwrite and valid_saved_result(output_path, model_id, schema):
            counters["skipped"] += 1
            continue

        try:
            chunks = split_model_card(
                processor, prompt, template, model_id, card_text,
                args.max_input_tokens, args.mode,
            )
            print(f"{model_id}: {len(chunks)} chunk(s)", flush=True)
            combined = None
            for index, chunk in enumerate(chunks):
                full_prompt = build_prompt(prompt, template, model_id, chunk)
                # Same fingerprint recipe and path convention as LONG-v2.
                fingerprint = hashlib.sha256(
                    (args.model + "\n" + str(args.max_new_tokens) + "\n" + full_prompt).encode("utf-8")
                ).hexdigest()[:16]
                checkpoint = (
                    checkpoint_root
                    / output_path.parent.relative_to(args.output)
                    / output_path.stem
                    / f"chunk_{index:04d}_{fingerprint}.json"
                )

                partial = None
                if not args.overwrite and checkpoint.is_file():
                    try:
                        cached = json.loads(checkpoint.read_text(encoding="utf-8"))
                        validate_extraction(cached, schema)
                        partial = cached
                    except (OSError, ValueError, TypeError):
                        pass

                if partial is None:
                    partial = extract_metadata(processor, model, full_prompt, args.max_new_tokens)
                    validate_extraction(partial, schema)
                    atomic_json(checkpoint, partial)

                combined = partial if combined is None else merge_values(combined, partial)

            validate_extraction(combined, schema)
            atomic_json(output_path, {"model_id": model_id, **combined})
            counters["success"] += 1
        except Exception as error:
            atomic_json(output_path, {
                "error": type(error).__name__,
                "message": str(error),
                "model_id": model_id,
            })
            counters["failed"] += 1
            print(f"FAILED {model_id}: {type(error).__name__}: {error}", flush=True)

    print(
        f"Finished. Success: {counters['success']}; "
        f"already completed: {counters['skipped']}; "
        f"failed: {counters['failed']}"
    )
    print(f"Per-model JSON output: {args.output}")
    print(f"Chunk checkpoints: {checkpoint_root}")
    return counters


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                        help="Filtered Model Cards JSON from the preprocessing notebook")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="Directory for per-model extracted JSON (not the published consolidated file)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--mode", choices=("auto", "short", "long"), default="auto",
                        help="Use historical line-based ('short') or structured ('long') chunking; "
                             "'auto' uses structured chunking only when necessary")
    parser.add_argument("--limit", type=int, default=None,
                        help="Number of Model Cards to process (useful for a small test)")
    parser.add_argument("--max-input-tokens", type=int, default=8000)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--gpu-memory", default=DEFAULT_MAX_MEMORY,
                        help="Comma-separated GPU memory caps, e.g. '36GiB,38GiB'")
    parser.add_argument("--overwrite", action="store_true",
                        help="Recompute completed models and ignore existing checkpoints")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.max_input_tokens < 1 or args.max_new_tokens < 1:
        parser.error("Token limits must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    if not args.input.is_file():
        raise FileNotFoundError(
            f"Filtered input not found: {args.input}. "
            "First run notebooks/model_cards_preprocessing.ipynb to generate it."
        )
    prompt, template, schema = load_prompt()
    processor, model = load_model(args.model, args.gpu_memory)
    process_cards(args, processor, model, prompt, template, schema)


if __name__ == "__main__":
    main()
