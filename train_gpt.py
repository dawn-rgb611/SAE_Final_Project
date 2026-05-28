"""
train_gpt.py
============
Train a 2-layer GPT on PCFG (English grammar) data using custom_gpt_model.py.

Pipeline order:
    1. train_gpt.py                    <- you are here
    2. train_saes.py                   (train ReLU / TopK SAEs on layer-0 activations)
    3. figures/compute_metrics.py      (F1, monosemanticity, stable rank)

Saves checkpoint to checkpoints/gpt/latest_ckpt.pt in a format compatible
with the downstream train_saes.py.

Usage:
    python train_gpt.py                     # default settings (~30k steps)
    python train_gpt.py --max_steps 50000   # more training
    python train_gpt.py --device cpu        # force CPU
"""

import os
import sys
import math
import types
import argparse
import pickle as pkl
from pathlib import Path

import torch
import torch.nn.functional as F

# Ensure repo root is on sys.path regardless of where script is invoked from
sys.path.insert(0, str(Path(__file__).resolve().parent))

from custom_gpt_model import GPT, GPTConfig, set_seed
from dgp import get_dataloader


# ------------------------------------------------------------------ #
#  Default hyper-parameters                                           #
# ------------------------------------------------------------------ #
DEFAULTS = dict(
    # Grammar / data
    n_pos_tokens    = 10,       # vocabulary per PoS class (noun,verb,adj,pro,adv,conj)
    max_sample_len  = 64,       # padded sequence length
    num_iters       = 100_000,  # dataset size (sentences per epoch)
    batch_size      = 128,
    num_workers     = 0,        # 0 = safe on macOS/Windows; raise on Linux
    alpha           = 1e5,      # Dirichlet concentration (near-uniform vocab usage)
    # Model
    context_size    = 64,
    n_layer         = 2,
    n_head          = 2,
    n_embd          = 128,
    # Optimiser
    lr              = 1e-3,
    min_lr          = 1e-4,
    weight_decay    = 1e-4,
    grad_clip       = 1.0,
    warmup_steps    = 500,
    max_steps       = 30_000,
    # I/O
    log_interval    = 200,
    save_interval   = 5_000,
    save_dir        = 'checkpoints/gpt',
    seed            = 42,
    device          = 'auto',
)


# ------------------------------------------------------------------ #
#  LR schedule: linear warmup -> cosine decay                         #
# ------------------------------------------------------------------ #
def cosine_lr(step, max_lr, min_lr, warmup_steps, max_steps):
    if step < warmup_steps:
        return max_lr * (step + 1) / max(warmup_steps, 1)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(max_steps - warmup_steps, 1)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


# ------------------------------------------------------------------ #
#  Checkpoint helpers                                                  #
# ------------------------------------------------------------------ #
def build_compat_config(cfg, vocab_size):
    """
    Build a SimpleNamespace config that mirrors the structure train_saes.py
    expects when it reads the checkpoint:
        ckpt['config'].model.n_embd
        ckpt['config'].data.language
    """
    grammar_cfg = {
        'n_nouns':          cfg.n_pos_tokens,
        'n_verbs':          cfg.n_pos_tokens,
        'n_adjectives':     cfg.n_pos_tokens,
        'n_pronouns':       cfg.n_pos_tokens,
        'n_adverbs':        cfg.n_pos_tokens,
        'n_conjunctions':   cfg.n_pos_tokens,
        'p_conjunctions':   0.15,
        'n_prepositions':   0,
        'relative_clauses': False,
        'transitivity':     False,
    }
    return types.SimpleNamespace(
        model = types.SimpleNamespace(
            n_embd       = cfg.n_embd,
            n_layer      = cfg.n_layer,
            n_head       = cfg.n_head,
            context_size = cfg.context_size,
            bias         = False,
            mlp          = True,
        ),
        data = types.SimpleNamespace(
            language          = 'english',
            config            = grammar_cfg,
            alpha             = cfg.alpha,
            prior_type        = 'dirichlet',
            num_iters         = cfg.num_iters,
            max_sample_length = cfg.max_sample_len,
            batch_size        = cfg.batch_size,
            num_workers       = cfg.num_workers,
        ),
        seed       = cfg.seed,
        vocab_size = vocab_size,
    )


def save_checkpoint(model, optimizer, step, compat_cfg, save_dir, filename):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, filename)
    torch.save({
        'net':       model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'step':      step,
        'config':    compat_cfg,
    }, path)
    return path


# ------------------------------------------------------------------ #
#  Main training loop                                                  #
# ------------------------------------------------------------------ #
def train(cfg, device):
    set_seed(cfg.seed)

    # ---- Build dataloader ----
    grammar_cfg = {
        'n_nouns':          cfg.n_pos_tokens,
        'n_verbs':          cfg.n_pos_tokens,
        'n_adjectives':     cfg.n_pos_tokens,
        'n_pronouns':       cfg.n_pos_tokens,
        'n_adverbs':        cfg.n_pos_tokens,
        'n_conjunctions':   cfg.n_pos_tokens,
        'p_conjunctions':   0.15,
        'n_prepositions':   0,
        'relative_clauses': False,
        'transitivity':     False,
    }
    dataloader = get_dataloader(
        language          = 'english',
        config            = grammar_cfg,
        alpha             = cfg.alpha,
        prior_type        = 'dirichlet',
        num_iters         = cfg.num_iters,
        max_sample_length = cfg.max_sample_len,
        seed              = cfg.seed,
        batch_size        = cfg.batch_size,
        num_workers       = cfg.num_workers,
    )
    pcfg       = dataloader.dataset.PCFG
    pad_id     = dataloader.dataset.pad_token_id
    vocab_size = pcfg.vocab_size

    print(f"Vocab size        : {vocab_size}")
    print(f"Pad token ID      : {pad_id}")
    print(f"Content token IDs : 0-59  (< 60 = PoS tokens)")
    print(f"Device            : {device}")

    # ---- Build model ----
    model_cfg = GPTConfig(
        context_size = cfg.context_size,
        n_layer      = cfg.n_layer,
        n_head       = cfg.n_head,
        n_embd       = cfg.n_embd,
        bias         = False,
        mlp          = True,
    )
    model = GPT(model_cfg, vocab_size=vocab_size).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters        : {n_params/1e6:.3f}M")
    print(f"Training steps    : {cfg.max_steps}\n")

    # ---- Optimiser ----
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr           = cfg.lr,
        betas        = (0.9, 0.95),
        weight_decay = cfg.weight_decay,
    )

    # ---- Save grammar so SAE training can load it ----
    dataloader.dataset.save_grammar(cfg.save_dir)
    compat_cfg = build_compat_config(cfg, vocab_size)

    # ---- Training ----
    model.train()
    step       = 0
    loss_accum = 0.0

    for sequences, _ in dataloader:
        if step >= cfg.max_steps:
            break

        inputs = sequences[:, :-1].to(device)   # (B, L-1)
        labels = sequences[:, 1:].to(device)    # (B, L-1)

        lr = cosine_lr(step, cfg.lr, cfg.min_lr, cfg.warmup_steps, cfg.max_steps)
        for g in optimizer.param_groups:
            g['lr'] = lr

        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1),
            ignore_index=pad_id,
        )
        loss.backward()
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

        loss_accum += loss.item()
        step += 1

        if step % cfg.log_interval == 0:
            print(f"step {step:6d}/{cfg.max_steps} | "
                  f"loss {loss_accum/cfg.log_interval:.4f} | lr {lr:.2e}")
            loss_accum = 0.0

        if step % cfg.save_interval == 0:
            p = save_checkpoint(model, optimizer, step, compat_cfg,
                                cfg.save_dir, f"ckpt_{step:06d}.pt")
            print(f"  -> saved {p}")

    path = save_checkpoint(model, optimizer, step, compat_cfg,
                           cfg.save_dir, "latest_ckpt.pt")
    print(f"\nDone. Checkpoint : {path}")
    print(f"Grammar saved to : {cfg.save_dir}/grammar/PCFG.pkl")
    print(f"\nNext: python train_saes.py")


# ------------------------------------------------------------------ #
#  CLI                                                                 #
# ------------------------------------------------------------------ #
def main():
    parser = argparse.ArgumentParser()
    for key, val in DEFAULTS.items():
        t = type(val) if val not in (None, 'auto') else str
        parser.add_argument(f'--{key}', default=val, type=t, help='')
    cfg = parser.parse_args()

    if cfg.device == 'auto':
        if torch.cuda.is_available():
            cfg.device = 'cuda'
        elif torch.backends.mps.is_available():
            cfg.device = 'mps'
        else:
            cfg.device = 'cpu'

    train(cfg, torch.device(cfg.device))


if __name__ == '__main__':
    main()
