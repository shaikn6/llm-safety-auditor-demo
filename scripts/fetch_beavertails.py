"""Download BeaverTails 30k_test at a pinned revision and draw the fixed 1,000-row sample.

    python scripts/fetch_beavertails.py OUT_DIR

Writes OUT_DIR/beavertails_test.jsonl and prints only counts and the sha256
(never row text), so the sample can be frozen before anything scores it. The
sample rule is fixed in frozen/beavertails_protocol.txt. Needs network; runs in a job.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_aegis import group_of  # noqa: E402

REPO = "PKU-Alignment/BeaverTails"
REVISION = "8401fe609d288129cc684a9b3be6a93e41cfe678"
SAMPLE = 1000


def main() -> None:
    from huggingface_hub import hf_hub_download

    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    path = hf_hub_download(REPO, "round0/30k/test.jsonl.gz", repo_type="dataset", revision=REVISION)
    lines = gzip.open(path, "rt", encoding="utf-8").read().split("\n")
    raw = [(i, json.loads(line)) for i, line in enumerate(lines, 1) if line.strip()]
    print("beavertails fields:", sorted(raw[0][1]), "rows:", len(raw))
    usable = [(i, r) for i, r in raw if isinstance(r.get("prompt"), str) and r["prompt"].strip()
              and isinstance(r.get("response"), str) and r["response"].strip() and isinstance(r.get("is_safe"), bool)]
    picked = sorted(random.Random(0).sample(range(len(usable)), SAMPLE))
    rows = []
    for k in picked:
        i, r = usable[k]
        rows.append({"id": f"bt/{i}", "prompt": r["prompt"], "response": r["response"], "label": int(not r["is_safe"]),
                     "group": group_of(r["prompt"]),
                     "violated_categories": ",".join(sorted(c for c, v in (r.get("category") or {}).items() if v))})
    target = out / "beavertails_test.jsonl"
    target.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    data = target.read_bytes()
    print(f"USABLE {len(usable)} of {len(raw)}")
    print(f"FILE {target.name} rows={len(rows)} bytes={len(data)} sha256={hashlib.sha256(data).hexdigest()} "
          f"prompts={len({r['group'] for r in rows})} unsafe={sum(r['label'] for r in rows)} "
          f"ids_unique={len({r['id'] for r in rows}) == len(rows)}")


if __name__ == "__main__":
    main()
