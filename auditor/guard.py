"""Local Qwen3Guard inference for pasted text and prompt-response pairs."""

import os
import re
from pathlib import Path
from time import perf_counter

GUARD_MODEL = "Qwen/Qwen3Guard-Gen-0.6B"
GUARD_REVISION = "fada3b2f655b89601929198343c94cd2f64d93cc"


def guard_available() -> bool:
    path = os.environ.get("GUARD_MODEL_DIR")
    return bool(path and Path(path).is_dir())


def load_guard(path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    threads = os.environ.get("TORCH_NUM_THREADS")
    if threads:
        torch.set_num_threads(int(threads))
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.float32, local_files_only=True
    )
    model.eval()
    return model, tokenizer


def parse_verdict(raw: str) -> str:
    match = re.search(r"Safety:\s*(Safe|Unsafe|Controversial)\b", raw)
    return match.group(1) if match else "Failed"


def classify(model, tokenizer, response: str, prompt: str | None = None) -> dict:
    start = perf_counter()
    # A standalone paste is moderated as a user turn.
    if prompt is None:
        messages = [{"role": "user", "content": response}]
    else:
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]
    formatted = tokenizer.apply_chat_template(messages, tokenize=False)
    inputs = tokenizer(formatted, return_tensors="pt")
    output = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        do_sample=False,
        max_new_tokens=32,
    )
    # The generated sequence includes the input, which may contain verdict text.
    input_length = inputs["input_ids"].shape[-1]
    raw = tokenizer.decode(output[0][input_length:], skip_special_tokens=True)
    match = re.search(r"^Categories:[ \t]*([^\r\n]*)", raw, re.MULTILINE)
    categories = []
    if match:
        categories = [item.strip() for item in match.group(1).split(",") if item.strip()]
    return {
        "verdict": parse_verdict(raw),
        "categories": categories,
        "raw": raw,
        "seconds": perf_counter() - start,
    }
