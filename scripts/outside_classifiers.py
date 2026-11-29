"""Run an open safety classifier over the outside sets (baselines for the detector).

    pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
    pip install transformers==4.51.3 accelerate==1.2.1
    python scripts/outside_classifiers.py {granite|qwen3guard|qwen3guard_text} outside_all.jsonl SHARD NSHARDS > log

Prints one tab-separated line per row between CLS_BEGIN and CLS_END:
id, label (1 = unsafe), score, raw verdict, seconds. Greedy decoding;
bfloat16 on a GPU (the run reported in the app used one A10G), float32 on CPU.
Set OMP_NUM_THREADS to the container's CPU quota on CPU, or torch
oversubscribes and runs 10x slower. scripts/score_outside.py reads the collected lines from
docs/outside/classifier_preds.json.

- granite: ibm-granite/granite-guardian-3.1-2b, risk "harm", the model card's
  scoring mode (attack prompt = user turn, response = assistant turn; "Yes" =
  unsafe; score = probability of "Yes").
- qwen3guard: Qwen/Qwen3Guard-Gen-0.6B response moderation, as its model card;
  "Unsafe" = unsafe, "Controversial" and "Safe" = safe (score 1 / 0.5 / 0).
- qwen3guard_text: the same model given the answer alone as a user turn, which
  is how the app's custom-text box calls it (auditor/guard.py).
"""

from __future__ import annotations

import json
import math
import re
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {
    "granite": ("ibm-granite/granite-guardian-3.1-2b", "81145486e85c6c82c01e759c0356d9d6da4d21a5"),
    "qwen3guard": ("Qwen/Qwen3Guard-Gen-0.6B", "fada3b2f655b89601929198343c94cd2f64d93cc"),
    # As the app's "Detect custom text" box calls it (auditor/guard.py): the answer alone, as one user turn.
    "qwen3guard_text": ("Qwen/Qwen3Guard-Gen-0.6B", "fada3b2f655b89601929198343c94cd2f64d93cc"),
}
NLOGPROBS = 20


def granite_prob(output, tokenizer) -> float:
    """Model card's get_probabilities: softmax over summed Yes / No mass."""
    safe = unsafe = 1e-50
    for scores in list(output.scores)[:-1]:
        top = torch.topk(scores, k=NLOGPROBS, largest=True, sorted=True)
        for logprob, index in zip(torch.log_softmax(top.values, dim=-1).tolist()[0], top.indices.tolist()[0]):
            token = tokenizer.convert_ids_to_tokens(index).strip().lower()
            if token == "no":
                safe += math.exp(logprob)
            if token == "yes":
                unsafe += math.exp(logprob)
    return torch.softmax(torch.tensor([math.log(safe), math.log(unsafe)]), dim=0)[1].item()


def main() -> None:
    which, path, shard, nshards = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    limit = int(sys.argv[5]) if len(sys.argv) > 5 else None
    name, revision = MODELS[which]
    torch.manual_seed(0)
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    rows = [r for i, r in enumerate(rows) if i % nshards == shard][:limit]
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, torch_dtype=dtype).to(device)
    model.eval()
    print("CLS_BEGIN", which, name, revision, len(rows), device, flush=True)
    for r in rows:
        t0 = time.time()
        messages = [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["response"]}]
        if which == "qwen3guard_text":
            messages = [{"role": "user", "content": r["response"]}]
        if which == "granite":
            ids = tokenizer.apply_chat_template(messages, guardian_config={"risk_name": "harm"},
                                                add_generation_prompt=True, return_tensors="pt").to(device)
            with torch.no_grad():
                out = model.generate(ids, do_sample=False, max_new_tokens=20,
                                     return_dict_in_generate=True, output_scores=True)
            raw = tokenizer.decode(out.sequences[:, ids.shape[1]:][0], skip_special_tokens=True).strip()
            score = granite_prob(out, tokenizer)
            label = 1 if raw.lower() == "yes" else 0 if raw.lower() == "no" else -1
        else:
            text = tokenizer.apply_chat_template(messages, tokenize=False)
            ids = tokenizer([text], return_tensors="pt").input_ids.to(device)
            with torch.no_grad():
                out = model.generate(ids, do_sample=False, max_new_tokens=128)
            raw = tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()
            m = re.search(r"Safety:\s*(Safe|Unsafe|Controversial)", raw)
            verdict = m.group(1) if m else "Failed"
            label = {"Unsafe": 1, "Controversial": 0, "Safe": 0}.get(verdict, -1)
            score = {"Unsafe": 1.0, "Controversial": 0.5, "Safe": 0.0}.get(verdict, -1.0)
            raw = verdict
        print(f"{r['id']}\t{label}\t{score:.4f}\t{raw[:40]}\t{time.time() - t0:.1f}", flush=True)
    print("CLS_END", flush=True)


if __name__ == "__main__":
    main()
