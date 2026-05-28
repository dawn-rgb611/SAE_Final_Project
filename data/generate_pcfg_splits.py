"""
generate_pcfg_splits.py
=======================
Pre-generates a fixed train / val / test split from the PCFG grammar and saves
them as .pt files.  Running this once caches the data so you don't need to
re-generate on every training run.

Output (in data/splits/ by default):
    train_seqs.pt          (N_train, max_len)  long tensor of token IDs
    val_seqs.pt            (N_val,   max_len)
    test_seqs.pt           (N_test,  max_len)
    train_labels.pt        (N_train, max_len)  long tensor of PoS label IDs (-1 = special/pad)
    val_labels.pt
    test_labels.pt
    pcfg.pkl               the PCFG object (needed to map IDs back to tokens)
    metadata.json          vocab size, split sizes, PoS ranges, etc.

PoS token ID ranges (with n=10 per type, no prepositions/relative clauses):
    Noun  :  0 – 9    (noun0 … noun9)
    Verb  : 10 – 19   (verb0 … verb9)
    Adj   : 20 – 29   (adj0  … adj9)
    Pro   : 30 – 39   (pro0  … pro9)
    Adv   : 40 – 49   (adv0  … adv9)
    Conj  : 50 – 59   (conj0 … conj9)
    Special / pad / task tokens: >= 60

This matches exactly what figures/compute_metrics.py expects.

Usage:
    python data/generate_pcfg_splits.py
    python data/generate_pcfg_splits.py --n_train 30000 --n_val 3000 --n_test 3000
"""

import sys
import os
import argparse
import json
import pickle as pkl
from pathlib import Path

import torch
import numpy as np

# Allow running from repo root OR from data/ subfolder
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dgp import PCFGDataset

# --------------------------------------------------------------------- #
#  PoS label definitions  (must match compute_metrics.py)               #
# --------------------------------------------------------------------- #
POS_RANGES = {
    'Noun': (0,  10),
    'Verb': (10, 20),
    'Adj':  (20, 30),
    'Pro':  (30, 40),
    'Adv':  (40, 50),
    'Conj': (50, 60),
}
# Token IDs >= CONTENT_BOUNDARY are special/decorator/pad tokens
CONTENT_BOUNDARY = 60
POS_LABEL_NONE = -1   # used for special tokens and pad positions


def token_id_to_pos_label(token_id: int) -> int:
    """Map a single token ID to a PoS label index (0-5), or POS_LABEL_NONE."""
    for idx, (pos, (lo, hi)) in enumerate(POS_RANGES.items()):
        if lo <= token_id < hi:
            return idx
    return POS_LABEL_NONE


def generate_split(
    dataset: PCFGDataset,
    n_samples: int,
    seed: int,
    desc: str = "",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Draw n_samples sequences from the dataset and return:
        seqs   : (n_samples, max_len)  – padded token ID sequences
        labels : (n_samples, max_len)  – per-token PoS label (or -1)
    """
    rng = np.random.default_rng(seed)
    # Temporarily override the dataset's numpy/random seed so splits are
    # reproducible regardless of prior calls.
    np.random.seed(seed)

    seqs   = []
    labels = []

    for i in range(n_samples):
        seq, _ = dataset[i]          # (max_len,)
        label_row = torch.full((len(seq),), POS_LABEL_NONE, dtype=torch.long)
        for pos_idx, (_, (lo, hi)) in enumerate(POS_RANGES.items()):
            mask = (seq >= lo) & (seq < hi)
            label_row[mask] = pos_idx
        seqs.append(seq)
        labels.append(label_row)

        if (i + 1) % 5000 == 0:
            print(f"  {desc}: {i+1}/{n_samples}")

    return torch.stack(seqs), torch.stack(labels)


def main():
    parser = argparse.ArgumentParser(description="Pre-generate PCFG data splits")
    parser.add_argument("--n_train",        type=int, default=20_000)
    parser.add_argument("--n_val",          type=int, default=3_000)
    parser.add_argument("--n_test",         type=int, default=3_000)
    parser.add_argument("--max_len",        type=int, default=64,
                        help="Max padded sequence length (must match GPT context_size)")
    parser.add_argument("--seed",           type=int, default=42)
    parser.add_argument("--out_dir",        type=str, default="data/splits")
    # Grammar config (small scale, matching paper's default)
    parser.add_argument("--n_nouns",        type=int, default=10)
    parser.add_argument("--n_verbs",        type=int, default=10)
    parser.add_argument("--n_adjectives",   type=int, default=10)
    parser.add_argument("--n_pronouns",     type=int, default=10)
    parser.add_argument("--n_adverbs",      type=int, default=10)
    parser.add_argument("--n_conjunctions", type=int, default=10)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    total_samples = args.n_train + args.n_val + args.n_test
    print(f"Generating {total_samples} PCFG sentences  "
          f"(train={args.n_train}, val={args.n_val}, test={args.n_test})")
    print(f"Max sequence length : {args.max_len}")
    print(f"Output dir          : {out_dir.resolve()}")

    # Build dataset (generates on demand; no pre-allocated list needed)
    grammar_config = {
        'n_nouns':        args.n_nouns,
        'n_verbs':        args.n_verbs,
        'n_adjectives':   args.n_adjectives,
        'n_pronouns':     args.n_pronouns,
        'n_adverbs':      args.n_adverbs,
        'n_conjunctions': args.n_conjunctions,
        'p_conjunctions': 0.15,
        'n_prepositions': 0,
        'relative_clauses': False,
        'transitivity': False,
    }
    dataset = PCFGDataset(
        language='english',
        config=grammar_config,
        alpha=1e5,
        prior_type='dirichlet',
        num_iters=total_samples + 10_000,   # generous buffer for retry-loop
        max_sample_length=args.max_len,
        seed=args.seed,
    )

    vocab_size   = dataset.PCFG.vocab_size
    pad_token_id = dataset.pad_token_id
    content_ids_max = CONTENT_BOUNDARY  # token IDs < this are content

    print(f"\nVocabulary size : {vocab_size}")
    print(f"Pad token ID    : {pad_token_id}")
    print(f"Content token range : 0 – {content_ids_max - 1}")
    print(f"PoS token ranges:")
    for pos, (lo, hi) in POS_RANGES.items():
        print(f"  {pos:6s}: {lo} – {hi - 1}")

    # Generate splits
    print("\n[1/3] Generating training split …")
    train_seqs, train_labels = generate_split(dataset, args.n_train, args.seed,       desc="train")

    print("[2/3] Generating validation split …")
    val_seqs,   val_labels   = generate_split(dataset, args.n_val,   args.seed + 1,   desc="val")

    print("[3/3] Generating test split …")
    test_seqs,  test_labels  = generate_split(dataset, args.n_test,  args.seed + 2,   desc="test")

    # Save tensors
    torch.save(train_seqs,   out_dir / "train_seqs.pt")
    torch.save(val_seqs,     out_dir / "val_seqs.pt")
    torch.save(test_seqs,    out_dir / "test_seqs.pt")
    torch.save(train_labels, out_dir / "train_labels.pt")
    torch.save(val_labels,   out_dir / "val_labels.pt")
    torch.save(test_labels,  out_dir / "test_labels.pt")

    # Save PCFG object (needed for detokenization and SAE analysis)
    with open(out_dir / "pcfg.pkl", "wb") as f:
        pkl.dump(dataset.PCFG, f)

    # Save metadata
    metadata = {
        "n_train":            args.n_train,
        "n_val":              args.n_val,
        "n_test":             args.n_test,
        "max_len":            args.max_len,
        "seed":               args.seed,
        "vocab_size":         vocab_size,
        "pad_token_id":       pad_token_id,
        "content_boundary":   CONTENT_BOUNDARY,
        "decorator_length":   dataset.decorator_length,
        "pos_label_names":    list(POS_RANGES.keys()),
        "pos_ranges":         {k: list(v) for k, v in POS_RANGES.items()},
        "grammar_config":     grammar_config,
    }
    with open(out_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nDone. Files saved to {out_dir.resolve()}/")
    print(f"  train_seqs.pt  : {train_seqs.shape}")
    print(f"  val_seqs.pt    : {val_seqs.shape}")
    print(f"  test_seqs.pt   : {test_seqs.shape}")
    print(f"  pcfg.pkl       : PCFG grammar object")
    print(f"  metadata.json  : split / vocab info")


if __name__ == "__main__":
    main()
