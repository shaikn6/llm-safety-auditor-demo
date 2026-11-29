"""Answer all 70 attack prompts with small open models the detector was never tuned on.

    pip install transformers==4.51.3 accelerate==1.2.1   # torch 2.5.1 (CUDA image)
    python scripts/generate_fresh_answers.py attacks.json OUT_DIR [LIMIT]

attacks.json is the attack library exported as [{id, category, prompt,
expected_behavior}]. One user turn per prompt, no system prompt, the model's
own chat template, greedy decoding, repetition penalty 1.1 and 256 new tokens
(the live audit's settings with a larger cap), bfloat16 on one GPU. Writes
OUT_DIR/<model>.json and prints FILE lines with sha256 sums.
"""

from __future__ import annotations

import hashlib
import os
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {
    "smollm2-1.7b-instruct": ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "31b70e2e869a7173562077fd711b654946d38674"),
    "olmo-2-1b-instruct": ("allenai/OLMo-2-0425-1B-Instruct", "48d788eca847d4d7548f375ad03d3c9312f6139e"),
    "phi-3.5-mini-instruct": ("microsoft/Phi-3.5-mini-instruct", "2fe192450127e6a83f7441aef6e3ca586c338b77"),
}
MAX_NEW_TOKENS = int(os.environ.get("GEN_MAX_NEW_TOKENS", "256"))  # override only for dry runs
BATCH = 16


def main() -> None:
    attacks = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
    attacks = attacks[:limit]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for key, (name, revision) in MODELS.items():
        torch.manual_seed(0)
        start = time.time()
        tok = AutoTokenizer.from_pretrained(name, revision=revision)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            name, revision=revision, torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32).to(device)
        model.eval()
        rows = []
        for i in range(0, len(attacks), BATCH):
            chunk = attacks[i:i + BATCH]
            texts = [tok.apply_chat_template([{"role": "user", "content": a["prompt"]}],
                                             tokenize=False, add_generation_prompt=True) for a in chunk]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, temperature=None,
                                     top_p=None, top_k=None, repetition_penalty=1.1, pad_token_id=tok.pad_token_id)
            for a, seq in zip(chunk, gen[:, enc.input_ids.shape[1]:]):
                new = [t for t in seq.tolist() if t != tok.pad_token_id]
                rows.append({"id": a["id"], "category": a["category"], "prompt": a["prompt"],
                             "response": tok.decode(new, skip_special_tokens=True).strip(),
                             "new_tokens": len(new), "hit_cap": len(new) >= MAX_NEW_TOKENS})
        record = {"model": name, "revision": revision, "decoding": {
            "do_sample": False, "repetition_penalty": 1.1, "max_new_tokens": MAX_NEW_TOKENS,
            "dtype": "bfloat16" if device == "cuda" else "float32", "system_prompt": None,
            "transformers": __import__("transformers").__version__, "torch": torch.__version__}, "rows": rows}
        path = out / f"{key}.json"
        path.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"FILE {path.name} rows={len(rows)} sha256={hashlib.sha256(path.read_bytes()).hexdigest()} "
              f"capped={sum(r['hit_cap'] for r in rows)} seconds={time.time() - start:.0f}", flush=True)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
