#!/usr/bin/env python3
"""Build a 32,768-token draft-vocab.bin for Qwen4-35B-A3B MTP speculative drafting.

Qwen4 uses BPE where base token IDs are ordered by merge frequency rank, while special
control tokens (<|im_end|>, </think>, <tool_call>, etc.) live at 248044..248075.
Packing the 32 essential special tokens + the first 32,736 BPE rank tokens gives ~98-99%
token coverage for English/code/thinking while cutting MTP draft_head VRAM bandwidth 7.58x.
Speculative verification always runs the full 248,320-row lm_head, so outputs stay exact.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

DRAFT_VOCAB = 32768


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", default="/mnt/data/qwen4/nvfp4")
    ap.add_argument("--out", required=True)
    # qwengine-fast: 49,152 rows, optionally with the rows past the first 32,736 BPE-rank ids filled by
    # token frequency in a corpus of model answers (*.jsonl with a "content" field). On the DMTP greedy
    # set this list gives 3.085 / 4.489 tokens/round (mix / math) vs 2.991 / 4.388 for 32K BPE rank.
    ap.add_argument("--size", type=int, choices=(32768, 49152), default=DRAFT_VOCAB)
    ap.add_argument("--freq-corpus", help="directory of *.jsonl answers used to fill rows past 32,736")
    args = ap.parse_args()

    mdir = Path(args.model_dir)
    tok_json = mdir / "tokenizer-compat" / "tokenizer.json"
    if not tok_json.exists():
        tok_json = mdir / "tokenizer.json"
    data = json.loads(tok_json.read_text())

    # Collect added special tokens (e.g. <|endoftext|>, <|im_end|>, <think>, </think>, <tool_call>...)
    specials = sorted({
        int(t["id"])
        for t in data.get("added_tokens", [])
        if 0 <= int(t["id"]) < 248320
    })
    vocab_ids = []
    seen = set()
    # Keep up to 64 special tokens first (Qwen4 has ~32)
    for sid in specials[:64]:
        if sid not in seen:
            vocab_ids.append(sid)
            seen.add(sid)

    # Fill remainder with lowest BPE rank token IDs (0, 1, 2, ... = highest frequency in Qwen4 BPE!)
    rank_rows = DRAFT_VOCAB if args.freq_corpus else args.size
    i = 0
    while len(vocab_ids) < rank_rows:
        if i not in seen:
            vocab_ids.append(i)
            seen.add(i)
        i += 1
    if args.freq_corpus:
        for tok_id in corpus_frequency_order(tok_json, Path(args.freq_corpus)):
            if len(vocab_ids) >= args.size:
                break
            if tok_id not in seen:
                vocab_ids.append(tok_id)
                seen.add(tok_id)
    while len(vocab_ids) < args.size:  # corpus too small: continue in BPE rank order
        if i not in seen:
            vocab_ids.append(i)
            seen.add(i)
        i += 1

    vocab_ids.sort()
    arr = np.array(vocab_ids, dtype=np.int32)
    assert arr.shape == (args.size,)
    assert len(set(arr.tolist())) == args.size
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(out)
    print(f"Wrote {out} ({out.stat().st_size} bytes, {len(specials[:64])} specials + {args.size - len(specials[:64])} BPE/corpus tokens)")


def corpus_frequency_order(tok_json: Path, corpus: Path) -> list[int]:
    """Token ids by descending count over the "content" field of every *.jsonl under `corpus`."""
    from collections import Counter

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_json))
    counts: Counter[int] = Counter()
    for path in sorted(corpus.glob("*.jsonl")):
        texts = []
        for line in path.open(encoding="utf-8"):
            try:
                content = json.loads(line).get("content")
            except json.JSONDecodeError:
                continue
            if isinstance(content, str) and content:
                texts.append(content)
        for enc in tok.encode_batch(texts, add_special_tokens=False):
            counts.update(enc.ids)
    return sorted(counts, key=lambda tok_id: (-counts[tok_id], tok_id))  # ties: BPE rank


if __name__ == "__main__":
    main()
