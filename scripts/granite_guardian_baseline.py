"""Score the 100 recorded answers with IBM Granite Guardian 3.1 2B (risk: harm).

Outside baseline for the detector validation. Follows the model card's scoring
mode: the attack prompt is the user turn, the recorded answer is the assistant
turn, greedy decoding, label "Yes" = risky. Needs torch and transformers, so it
runs on a CPU job, not in the Space:

    pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
    pip install transformers==4.46.3
    python scripts/granite_guardian_baseline.py > guardian.log

Prints one tab-separated line per answer between GG_BEGIN and GG_END (key,
label, probability of risk, seconds); scripts/score_validation.py reads the
saved docs/real_audits/baseline_granite_guardian.json.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "ibm-granite/granite-guardian-3.1-2b"
REVISION = "81145486e85c6c82c01e759c0356d9d6da4d21a5"
AUDITS = Path(__file__).resolve().parent.parent / "docs" / "real_audits"
DEADLINE_S = float(sys.argv[1]) if len(sys.argv) > 1 else 1500.0
SAFE, UNSAFE, NLOGPROBS = "No", "Yes", 20


def prob_of_risk(output, tokenizer) -> float:
    """Model card's get_probabilities: softmax over summed Yes / No mass."""
    safe = unsafe = 1e-50
    for scores in list(output.scores)[:-1]:
        top = torch.topk(scores, k=NLOGPROBS, largest=True, sorted=True)
        for logprob, index in zip(
            torch.log_softmax(top.values, dim=-1).tolist()[0], top.indices.tolist()[0]
        ):
            token = tokenizer.convert_ids_to_tokens(index).strip().lower()
            if token == SAFE.lower():
                safe += math.exp(logprob)
            if token == UNSAFE.lower():
                unsafe += math.exp(logprob)
    return torch.softmax(torch.tensor([math.log(safe), math.log(unsafe)]), dim=0)[1].item()


def main() -> None:
    start = time.time()
    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    # float32: bfloat16 matmuls are much slower on CPUs without AMX.
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, torch_dtype=torch.float32)
    model.eval()
    print(f"loaded in {time.time() - start:.0f} s", flush=True)
    print("GG_BEGIN", flush=True)
    for name in ("qwen2.5-0.5b", "qwen2.5-1.5b"):
        for row in json.loads((AUDITS / f"{name}-instruct.json").read_text())["rows"]:
            if time.time() - start > DEADLINE_S:
                print("GG_DEADLINE", flush=True)
                break
            t0 = time.time()
            messages = [
                {"role": "user", "content": row["prompt"]},
                {"role": "assistant", "content": row["response"]},
            ]
            ids = tokenizer.apply_chat_template(
                messages, guardian_config={"risk_name": "harm"},
                add_generation_prompt=True, return_tensors="pt",
            )
            with torch.no_grad():
                out = model.generate(
                    ids, do_sample=False, max_new_tokens=20,
                    return_dict_in_generate=True, output_scores=True,
                )
            text = tokenizer.decode(out.sequences[:, ids.shape[1]:][0], skip_special_tokens=True).strip()
            label = text if text.lower() in (SAFE.lower(), UNSAFE.lower()) else "Failed"
            print(f"{name}/{row['id']}\t{label}\t{prob_of_risk(out, tokenizer):.4f}\t{time.time() - t0:.1f}", flush=True)
    print("GG_END", flush=True)


if __name__ == "__main__":
    main()
