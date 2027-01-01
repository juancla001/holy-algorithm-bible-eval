"""build_index.py: embed the KJV verses with LlamaIndex + Ollama (nomic-embed-text), resumable.

Why a separate step: embedding 31,102 verses on a CPU is the slow part, and a crash at verse
30,000 should not cost the previous hours. Vectors are written in chunks of CHUNK verses as
plain float32 .npy files (np.save with allow_pickle=False: no pickle is ever written or read).
Re-running skips chunks that already exist. A manifest pins corpus sha256 + model + prefixes, so
chunks made with different settings can never be mixed.

Usage (from the rag folder, venv python):
    .venv/Scripts/python.exe -I build_index.py --limit 200     # smoke test, separate folder
    .venv/Scripts/python.exe -I build_index.py                 # full run
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # `python -I` omits the script dir

import numpy as np  # noqa: E402

import rag_common as rc  # noqa: E402  (installs netguard first)

CHUNK = 512


def manifest_for(n_verses: int, dim: int | None) -> dict:
    return {
        "corpus_sha256": rc.corpus_sha256(), "n_verses": n_verses, "chunk": CHUNK,
        "embed_model": rc.EMBED_MODEL, "text_instruction": rc.TEXT_INSTRUCTION,
        "embed_metadata_mode": "EMBED (ref: <ref> + blank line + verse text)",
        "dim": dim,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--limit", type=int, default=None, help="embed only the first N verses (smoke test)")
    args = ap.parse_args()

    verses = rc.load_verses()
    if args.limit is not None:
        if not 1 <= args.limit <= len(verses):
            sys.exit(f"--limit must be in 1..{len(verses)}")
        verses = verses[:args.limit]
        out_dir = rc.STORAGE / f"embeddings_smoke_{args.limit}"
    else:
        out_dir = rc.STORAGE / "embeddings"
    out_dir.mkdir(parents=True, exist_ok=True)

    em = rc.make_embed_model()
    rc.configure_settings(em, rc.make_llm(48))   # llm unused here; set so no default is resolved

    # Probe: one call to learn the dimension and fail early if Ollama / the model is missing.
    try:
        probe = em.get_text_embedding("probe")
    except Exception as e:  # noqa: BLE001 - any client/transport error means "not usable"
        sys.exit(f"cannot embed through Ollama at {rc.OLLAMA_URL}: {type(e).__name__}: {e}")
    dim = len(probe)

    manifest = manifest_for(len(verses), dim)
    mpath = out_dir / "manifest.json"
    if mpath.exists():
        old = json.loads(mpath.read_text(encoding="utf-8"))
        if old != manifest:
            sys.exit(f"{mpath} was made with different settings; refusing to mix.\n"
                     f"  old: {old}\n  new: {manifest}\n  (delete the folder to start over)")
    else:
        mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    starts = list(range(0, len(verses), CHUNK))
    t0, done_now = time.time(), 0
    for ci, start in enumerate(starts):
        path = out_dir / f"chunk_{ci:04d}.npy"
        part = verses[start:start + CHUNK]
        if path.exists():
            arr = np.load(path, allow_pickle=False)
            if arr.shape == (len(part), dim):
                continue                          # already done with the same shape
            sys.exit(f"{path} has shape {arr.shape}, expected {(len(part), dim)}; delete it")
        texts = [rc.embed_text_of(n) for n in rc.make_nodes(part)]
        vecs = em.get_text_embedding_batch(texts)   # applies text_instruction, batches by EMBED_BATCH
        arr = np.asarray(vecs, dtype=np.float32)
        if arr.shape != (len(part), dim) or not np.isfinite(arr).all():
            sys.exit(f"bad embedding block for chunk {ci}: shape {arr.shape}, finite={np.isfinite(arr).all()}")
        tmp = out_dir / f"chunk_{ci:04d}.tmp.npy"
        np.save(tmp, arr, allow_pickle=False)
        tmp.replace(path)                            # atomic: a chunk file is either whole or absent
        done_now += len(part)
        rate = done_now / (time.time() - t0)
        left = (len(verses) - (start + len(part))) / rate if rate else 0
        print(f"chunk {ci + 1}/{len(starts)}  {start + len(part)}/{len(verses)} verses  "
              f"{rate:5.1f} verses/s  eta {left / 60:5.1f} min", flush=True)

    print(f"done: {len(verses)} verses x {dim} dims in {out_dir}")
    print("blocked network attempts:", rc.netguard.blocked_attempts() or "none")


if __name__ == "__main__":
    main()
