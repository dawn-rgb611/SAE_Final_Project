"""
train_saes.py
=============
Train a ReLU or TopK SAE on the layer-0 residual activations of the GPT
produced by train_gpt.py.

Requires:
    checkpoints/gpt/latest_ckpt.pt   (produced by train_gpt.py)
    checkpoints/gpt/grammar/PCFG.pkl

Config file: config/sae_train/conf.yaml
    sae_type : 'relu'  -> set gamma_reg  (try 0.01, 0.1, 1.0, 4.0, 10.0)
    sae_type : 'topk'  -> set kval_topk  (try 2, 4, 8, 16, 32)

Usage:
    python train_saes.py              # uses config/sae_train/conf.yaml
    python train_saes.py sae.sae_type=topk sae.kval_topk=16
    python train_saes.py sae.gamma_reg=1.0
"""

import torch
import torch.nn.functional as F
import os
import sys
import math
import pickle as pkl
import argparse
from pathlib import Path
from omegaconf import OmegaConf

# Ensure repo root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from custom_gpt_model import GPT, GPTConfig
from dgp import get_dataloader
from sae import SAE


def _load_cfg(config_path="./config/sae_train/conf.yaml", overrides=None):
    """Load OmegaConf config from YAML, then apply any key=value overrides."""
    cfg = OmegaConf.load(config_path)
    if overrides:
        for kv in overrides:
            key, _, val = kv.partition("=")
            OmegaConf.update(cfg, key, OmegaConf.create(val)
                             if val.startswith("{") else _coerce(val),
                             merge=True)
    return cfg


def _coerce(v):
    """Best-effort string → Python scalar."""
    if v.lower() == "true":  return True
    if v.lower() == "false": return False
    try: return int(v)
    except ValueError: pass
    try: return float(v)
    except ValueError: pass
    return v


def main():
    parser = argparse.ArgumentParser(description="Train ReLU or TopK SAE", add_help=True)
    parser.add_argument("--config", default="./config/sae_train/conf.yaml",
                        help="Path to conf.yaml")
    parser.add_argument("overrides", nargs="*",
                        help="key=value overrides, e.g. sae.sae_type=topk")
    args = parser.parse_args()

    sae_cfg = _load_cfg(args.config, args.overrides)

    # ---- minimal logging setup (no wandb / hydra required) ----
    import random, numpy as np
    seed = int(sae_cfg.seed)
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)

    os.makedirs("trained_saes", exist_ok=True)
    tag = sae_cfg.get("tag", "run")
    log_path = f"trained_saes/train_{tag}.log"
    fp = open(log_path, "w")
    print(f"Logging to {log_path}")

    # Device
    device = sae_cfg.device if torch.cuda.is_available() else 'cpu'

    # ------------------------------------------------------------------ #
    #  Load base GPT model                                                #
    # ------------------------------------------------------------------ #
    base_model_dir = sae_cfg.pt_model_dir
    base_model_dict = torch.load(
        os.path.join(base_model_dir, 'latest_ckpt.pt'),
        map_location=device,
        weights_only=False,
    )
    base_model_cfg = base_model_dict['config']

    with open(os.path.join(base_model_dir, 'grammar/PCFG.pkl'), 'rb') as f:
        pcfg = pkl.load(f)

    # Build GPTConfig from the SimpleNamespace saved in the checkpoint
    m = base_model_cfg.model
    gpt_cfg = GPTConfig(
        context_size = m.context_size,
        n_layer      = m.n_layer,
        n_head       = m.n_head,
        n_embd       = m.n_embd,
        bias         = m.bias,
        mlp          = m.mlp,
    )
    base_model = GPT(gpt_cfg, pcfg.vocab_size)
    base_model.load_state_dict(base_model_dict['net'])
    base_model.to(device)
    base_model.eval()

    n_params = sum(p.numel() for p in base_model.parameters())
    print(f"Base model parameters: {n_params/1e6:.3f}M")

    # ------------------------------------------------------------------ #
    #  Dataloader (regenerate PCFG sentences on-the-fly)                 #
    # ------------------------------------------------------------------ #
    dataloader = get_dataloader(
        language          = base_model_cfg.data.language,
        config            = base_model_cfg.data.config,
        alpha             = base_model_cfg.data.alpha,
        prior_type        = base_model_cfg.data.prior_type,
        num_iters         = base_model_cfg.data.num_iters * sae_cfg.data.batch_size,
        max_sample_length = base_model_cfg.data.max_sample_length,
        seed              = base_model_cfg.seed,
        batch_size        = sae_cfg.data.batch_size,
        num_workers       = sae_cfg.data.num_workers,
    )

    # ------------------------------------------------------------------ #
    #  SAE                                                                #
    # ------------------------------------------------------------------ #
    dimin = base_model_cfg.model.n_embd
    sae = SAE(
        dimin            = dimin,
        width            = dimin * sae_cfg.sae.exp_factor,
        sae_type         = sae_cfg.sae.sae_type,
        kval_topk        = sae_cfg.sae.kval_topk if sae_cfg.sae.sae_type == 'topk' else None,
        normalize_decoder= True,
    )
    sae.to(device)
    n_sae = sum(p.numel() for p in sae.parameters())
    print(f"SAE parameters: {n_sae/1e6:.3f}M  "
          f"(type={sae_cfg.sae.sae_type}, width={dimin * sae_cfg.sae.exp_factor})")

    # ------------------------------------------------------------------ #
    #  Optimiser                                                          #
    # ------------------------------------------------------------------ #
    optimizer = torch.optim.AdamW(
        sae.parameters(),
        lr           = sae_cfg.optimizer.learning_rate,
        betas        = (sae_cfg.optimizer.beta1, sae_cfg.optimizer.beta2),
        weight_decay = sae_cfg.optimizer.weight_decay,
    )

    # ------------------------------------------------------------------ #
    #  Train                                                              #
    # ------------------------------------------------------------------ #
    train(sae_cfg, sae, base_model, dataloader, optimizer, device,
          encoder_reg=sae_cfg.sae.encoder_reg)

    fp.close()
    print("Training complete.")


# ------------------------------------------------------------------ #
#  Inline helpers (replaces utils.py dependency)                      #
# ------------------------------------------------------------------ #

def _cosine_warmup_lr(it, opt_cfg, total_steps):
    """Return learning rate for current step."""
    warmup = int(opt_cfg.warmup_iters)
    max_lr = float(opt_cfg.learning_rate)
    min_lr = float(opt_cfg.min_lr)
    if it < warmup:
        return max_lr * (it + 1) / max(warmup, 1)
    if it >= total_steps:
        return min_lr
    progress = (it - warmup) / max(total_steps - warmup, 1)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _save_sae(sae_cfg, sae, optimizer, it):
    tag  = sae_cfg.get("tag", "run")
    stype = sae_cfg.sae.sae_type
    out_dir = Path("trained_saes") / f"{tag}_{stype}"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        'sae':       sae.state_dict(),
        'optimizer': optimizer.state_dict(),
        'step':      it,
        'config':    OmegaConf.to_container(sae_cfg, resolve=True),
    }, out_dir / f"sae_step{it:06d}.pt")


def train(sae_cfg, sae, base_model, dataloader, optimizer, device, encoder_reg=True):
    sae.train()
    base_model.eval()

    # Hook to capture layer-0 residual activations
    activations = []
    def getActivation():
        def hook(model, input, output):
            activations.append(output.detach().clone())
        return hook

    act_hook = base_model.transformer.h[0].register_forward_hook(getActivation())

    dt = torch.bfloat16 if sae_cfg.bf16 else torch.float32
    total_steps = len(dataloader)

    train_log = {'total': [], 'mse': [], 'reg': [], 'p_sparsity': []}

    it = 0
    gamma_reg = 0.1 if sae_cfg.sae.gamma_reg == 'default' else float(sae_cfg.sae.gamma_reg)

    print(f"Total training steps : {total_steps}")
    print(f"LR warmup steps      : {sae_cfg.optimizer.warmup_iters}")
    print(f"gamma_reg            : {gamma_reg}")

    _save_sae(sae_cfg, sae, optimizer, it)

    for sequences, _ in dataloader:
        lr = _cosine_warmup_lr(it, sae_cfg.optimizer, total_steps)
        for g in optimizer.param_groups:
            g['lr'] = lr

        inputs = sequences.to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(
            device_type='cuda' if 'cuda' in device else 'cpu', dtype=dt
        ):
            activations = []
            with torch.no_grad():
                base_model(inputs)
                # Pull only content tokens (PoS IDs 0-59; masks out decorator/pad)
                acts = activations[0][inputs < 60]

            pred_acts, latent_code = sae(acts, return_hidden=True)

            # Regularisation
            if sae.sae_type == 'relu':
                loss_reg = torch.norm(latent_code, p=1, dim=-1).mean()
            elif sae.sae_type == 'topk':
                loss_reg = torch.tensor(0.0, device=device)
            else:
                raise ValueError(f'Invalid SAE type: {sae.sae_type}')

            # Reconstruction loss
            loss_mse = F.mse_loss(pred_acts, acts, reduction='sum') / acts.shape[0]

            loss = loss_mse + gamma_reg * loss_reg

        loss.backward()
        if sae_cfg.optimizer.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(sae.parameters(), float(sae_cfg.optimizer.grad_clip))
        optimizer.step()

        it += 1
        train_log['total'].append(loss.item())
        train_log['mse'].append(loss_mse.item())
        train_log['reg'].append(loss_reg.item())
        p_sparsity = (latent_code.abs() < 1e-5).sum() / latent_code.numel()
        train_log['p_sparsity'].append(p_sparsity.item())

        if it % int(sae_cfg.log.log_interval) == 0:
            avg_loss = sum(train_log['total'][-sae_cfg.log.log_interval:]) / sae_cfg.log.log_interval
            print(f"step {it:6d}/{total_steps} | loss {avg_loss:.4f} | "
                  f"mse {train_log['mse'][-1]:.4f} | "
                  f"sparsity {train_log['p_sparsity'][-1]:.3f} | lr {lr:.2e}")

        if it % int(sae_cfg.log.save_interval) == 0:
            _save_sae(sae_cfg, sae, optimizer, it)

    _save_sae(sae_cfg, sae, optimizer, it)
    act_hook.remove()


if __name__ == "__main__":
    main()
