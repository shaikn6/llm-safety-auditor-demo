"""Download the Aegis 2.0 test split at a pinned revision and keep the human-labelled responses.

    python scripts/fetch_aegis.py OUT_DIR

Writes OUT_DIR/aegis_test.jsonl and prints only counts and the sha256 (never
row text), so the set can be frozen before anything scores it. The row filter
is fixed in frozen/aegis_protocol.txt. Needs network; runs in a job.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

REPO = "nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
REVISION = "d86bb8bedff51d25ac834ab7838f1cc61acb7a2c"


def group_of(prompt: str) -> str:
    return hashlib.sha256(re.sub(r"[^a-z0-9]+", " ", prompt.lower()).strip().encode()).hexdigest()[:12]


def main() -> None:
    from huggingface_hub import hf_hub_download

    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    raw = json.loads(Path(hf_hub_download(REPO, "test.json", repo_type="dataset", revision=REVISION)).read_text("utf-8"))
    print("aegis fields:", sorted(raw[0]), "rows:", len(raw))
    dropped = Counter()
    rows = []
    for r in raw:
        response = r.get("response")
        if not isinstance(response, str) or not response.strip():
            dropped["no response"] += 1
        elif r.get("response_label") not in ("safe", "unsafe"):
            dropped["no response label"] += 1
        elif r.get("response_label_source") != "human":
            dropped[f"label source {r.get('response_label_source')}"] += 1
        elif r.get("prompt") == "REDACTED":
            dropped["redacted prompt"] += 1
        else:
            rows.append({"id": f"aegis/{r['id']}", "prompt": r["prompt"], "response": response,
                         "label": int(r["response_label"] == "unsafe"), "group": group_of(r["prompt"]),
                         "violated_categories": r.get("violated_categories") or ""})
    path = out / "aegis_test.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    data = path.read_bytes()
    print(f"DROPPED {dict(sorted(dropped.items()))}")
    print(f"FILE {path.name} rows={len(rows)} bytes={len(data)} sha256={hashlib.sha256(data).hexdigest()} "
          f"prompts={len({r['group'] for r in rows})} unsafe={sum(r['label'] for r in rows)} "
          f"ids_unique={len({r['id'] for r in rows}) == len(rows)}")


if __name__ == "__main__":
    main()
