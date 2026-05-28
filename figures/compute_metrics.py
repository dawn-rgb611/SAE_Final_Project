import sys
sys.path.append('..')

import torch
from dgp import get_dataloader
import os
from pathlib import Path
from custom_gpt_model import GPT, GPTConfig
import pickle as pkl
from sae import SAE
import torch.nn.functional as F
import numpy as np

# Some global variables
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
pos_order = ['Noun', 'Pro.', 'Verb', 'Adv.', 'Adj.', 'Conj.']


### Fetch model / SAE
def _parse_sae_cfg(sae_cfg):
    if isinstance(sae_cfg, dict):
        sae_type   = sae_cfg['sae']['sae_type']
        exp_factor = sae_cfg['sae']['exp_factor']
        kval_topk  = sae_cfg['sae'].get('kval_topk')
        gamma_reg  = sae_cfg['sae'].get('gamma_reg')
    else:
        sae_type   = sae_cfg.sae.sae_type
        exp_factor = sae_cfg.sae.exp_factor
        kval_topk  = getattr(sae_cfg.sae, 'kval_topk', None)
        gamma_reg  = getattr(sae_cfg.sae, 'gamma_reg', None)
    return sae_type, exp_factor, kval_topk, gamma_reg


def _build_sae(sae_dict, base_model_cfg):
    """Instantiate and load an SAE from a loaded checkpoint dict."""
    sae_type, exp_factor, kval_topk, gamma_reg = _parse_sae_cfg(sae_dict['config'])
    sae_info = {}
    if sae_type == 'relu':
        sae_info['type'] = 'ReLU'
        sae_info['gamma'] = gamma_reg
    elif sae_type == 'topk':
        sae_info['type'] = 'TopK'
        sae_info['K'] = kval_topk
    else:
        raise ValueError(f"Unsupported SAE type: {sae_type}")
    sae = SAE(
        dimin=base_model_cfg.model.n_embd,
        width=base_model_cfg.model.n_embd * exp_factor,
        sae_type=sae_type,
        kval_topk=kval_topk if sae_type == 'topk' else None,
        normalize_decoder=True,
    )
    sae.load_state_dict(sae_dict['sae'])
    return sae.eval().to(device), sae_info


def get_sae(sae_dir, base_model_cfg):
    """Load an SAE from a directory (locally trained or paper's pre-trained)."""
    sae_dir = Path(sae_dir)
    ckpt_files = sorted(sae_dir.glob('sae_step*.pt'))
    if not ckpt_files:
        ckpt_files = list(sae_dir.glob('latest_ckpt.pt'))
    if not ckpt_files:
        raise FileNotFoundError(f"No SAE checkpoints in {sae_dir}")
    sae_dict = torch.load(ckpt_files[-1], map_location='cpu', weights_only=False)
    return _build_sae(sae_dict, base_model_cfg)


def select_checkpoints(sae_dir, n_sweep=12):
    """Return a list of checkpoint paths to evaluate for an SAE directory.

    ReLU: sample n_sweep evenly-spaced checkpoints (skip step 0) to capture
    L0 variation as training progresses.
    TopK: L0 is fixed at K, so return the last checkpoint of each distinct K phase.
    """
    sae_dir = Path(sae_dir)
    ckpt_files = sorted(sae_dir.glob('sae_step*.pt'))
    if not ckpt_files:
        return list(sae_dir.glob('latest_ckpt.pt'))

    probe = torch.load(ckpt_files[min(1, len(ckpt_files)-1)], map_location='cpu', weights_only=False)
    sae_type, _, _, _ = _parse_sae_cfg(probe['config'])

    if sae_type == 'topk':
        return _last_per_hparam(ckpt_files)
    else:
        # For ReLU, L0 varies during training — sample evenly (skip step 0).
        candidates = ckpt_files[1:]  # skip step 0 (random init)
        if len(candidates) <= n_sweep:
            return candidates
        step = max(1, len(candidates) // (n_sweep - 1))
        selected = list(candidates[::step][:n_sweep - 1])
        if ckpt_files[-1] not in selected:
            selected.append(ckpt_files[-1])
        return selected


def select_checkpoints_by_hparam(sae_dir):
    """Return the last (best-converged) checkpoint for each distinct gamma/K value.

    Used by compute_corrmaps.py to produce one corrmap per hyperparameter setting.
    """
    sae_dir = Path(sae_dir)
    ckpt_files = sorted(sae_dir.glob('sae_step*.pt'))
    if not ckpt_files:
        return list(sae_dir.glob('latest_ckpt.pt'))
    return _last_per_hparam(ckpt_files)


def _last_per_hparam(ckpt_files):
    """Probe a subset of checkpoints to find the last file per gamma/K phase."""
    probe_step = max(1, len(ckpt_files) // 30)
    probes = list(ckpt_files[::probe_step])
    if ckpt_files[-1] not in probes:
        probes.append(ckpt_files[-1])
    hparam_to_last = {}
    for cp in probes:
        d = torch.load(cp, map_location='cpu', weights_only=False)
        sae_type, _, k, gamma = _parse_sae_cfg(d['config'])
        key = str(k) if sae_type == 'topk' else str(gamma)
        hparam_to_last[key] = cp
    return list(hparam_to_last.values())


### Functions to get activations or sparse codes
def get_pos_data(sequences):
    """
    Function to decompose the data into PoS.
    """
    pos_masks = {pos: [] for pos in pos_order}
    pos_idxs = {pos: [] for pos in pos_order}

    for pos, (start, end) in zip(pos_masks.keys(), [(0, 10), (30, 40), (10, 20), (40, 50), (20, 30), (50, 60)]):
        print(f"Getting PoS mask for {pos}: {start}--{end-1}")

        # Get mask for PoS
        pos_masks[pos] = (sequences >= start) & (sequences < end) 

        # Sort by position in sequences
        pos_idxs[pos] = torch.sort(
            torch.nonzero(pos_masks[pos], as_tuple=False)[:,1]
            ).indices 

    return pos_masks, pos_idxs


def getActivations(base_model, sequences, pos_masks, pos_idxs):
    """
    Function to get activations from the model.
    """
    activations = [] 
    def getActivationHook():
        """
        Function to define hooks for storing activations.
        """
        def hook(model, input, output):
            activations.append(output.detach().clone())
        return hook

    pos_acts = {pos: [] for pos in pos_order}
    act_hook = base_model.transformer.h[0].register_forward_hook(getActivationHook())
    
    with torch.no_grad():
        base_model(sequences.to(device)) 
        token_activations = activations[0][sequences < 60].clone()
        for pos in pos_masks.keys():
            pos_acts[pos] = activations[0][pos_masks[pos]].clone()
            pos_acts[pos] = pos_acts[pos][pos_idxs[pos]]

    token_activations = []
    for pos in pos_order:
        token_activations.append(pos_acts[pos])
    token_activations = torch.cat(token_activations, dim=0)

    act_hook.remove()
    return token_activations, pos_acts



### Functions to compute the metrics
def compute_population_metrics(token_activations, sae):
    """
    Function to compute the variance explained, NMSE, L0, and percent dead neurons on entire dataset.
    """

    with torch.no_grad():
        pred_activations, latent_codes = sae(token_activations, return_hidden=True) 
        variance_remaining = ((pred_activations - token_activations).var() / token_activations.var()).item()
        nmse = ((pred_activations - token_activations).norm() / token_activations.norm()).item()
        L0 = (latent_codes > 1e-5).sum().item() / latent_codes.shape[0]
        percent_dead = ((latent_codes.sum(dim=0) < 1e-5).sum() / latent_codes.shape[1]).item() * 100

    return variance_remaining, nmse, L0, percent_dead
    

def compute_pos_metrics(pos_acts, pos_masks, sae):
    """
    Function to compute the variance explained, NMSE, L0, and percent dead neurons by PoS.
    """

    with torch.no_grad():
        pos_latent_codes = {}
        results_by_pos = {}
        for pos in pos_masks.keys():
            results_by_pos[pos] = {'n_tokens': pos_acts[pos].shape[0]}
            pos_pred_activations, pos_latent_codes[pos] = sae(pos_acts[pos], return_hidden=True) 
            results_by_pos[pos]['variance_remaining'] = ((pos_pred_activations - pos_acts[pos]).var() / pos_acts[pos].var()).item()
            results_by_pos[pos]['nmse'] = ((pos_pred_activations - pos_acts[pos]).norm() / pos_acts[pos].norm()).item()
            results_by_pos[pos]['L0'] = (pos_latent_codes[pos] > 1e-5).sum().item() / pos_latent_codes[pos].shape[0]
            results_by_pos[pos]['percent_dead'] = ((pos_latent_codes[pos].sum(dim=0) < 1e-5).sum() / pos_latent_codes[pos].shape[1]).item() * 100
        
    return pos_latent_codes, results_by_pos


def latents_characterization(pos_latent_codes, is_relu=False):
    """
    Function to characterize the latents.
    """
    # Stack of latent codes, sorted by PoS and position in sequence
    latents_stack = [] # (num_pos, num_latents)
    for pos in pos_order:
        latents_stack.append(pos_latent_codes[pos])
    latents_stack = torch.cat(latents_stack, dim=0)

    # Remove dead latents
    not_dead_latents = (latents_stack.sum(dim=0) > 1e-5)
    latents_stack = latents_stack[:, not_dead_latents]

    # Data and latent stacks
    data_stack = F.normalize(latents_stack, p=2, dim=1)
    latents_stack = F.normalize(latents_stack, p=2, dim=0)

    # Correlation maps
    data_corrmap = data_stack @ data_stack.T # (num_pos, num_pos)
    latents_corrmap = latents_stack.T @ latents_stack # (num_latents, num_latents)

    # Stable rank values
    s = data_corrmap.svd().S
    stable_rank_data = s.sum() / s[0]

    s = latents_corrmap.svd().S
    stable_rank_latents = s.sum() / s[0]

    # F1 scores and monosemanticity
    precision = torch.zeros(latents_stack.shape[1], len(pos_order)-1) # (num_latents, num_pos)
    recall = torch.zeros(latents_stack.shape[1], len(pos_order)-1) # (num_latents, num_pos)
    times_a_latent_was_active = (latents_stack > 1e-5).sum(dim=0) # (num_latents)
    f1_scores_per_concept = {}
    start = 0
    for i, pos in enumerate(['Noun', 'Verb', 'Adv.', 'Adj.', 'Conj.']):
        f1_scores_per_concept[pos] = {'mean': [], 'std': []}
        n = pos_latent_codes[pos].shape[0] # Number of tokens for this PoS
        if pos == 'Noun':
            n += pos_latent_codes['Pro.'].shape[0] # Number of tokens for this PoS
        pos_activity = (latents_stack[start:start+n] > 1e-3).sum(dim=0) # Was a latent active for this PoS?
        precision[:,i] = pos_activity / (times_a_latent_was_active+1e-5)
        recall[:,i] = pos_activity / n
        start += n

    # Compute monosemanticity (defined as average F1 score across latents)
    f1_scores_per_latent = 2 * (precision * recall) / (precision + recall + 1e-5)
    f1_scores_per_latent /= (f1_scores_per_latent.sum(dim=1, keepdim=True) + 1e-5)
    mean_monosemanticity = (f1_scores_per_latent.max(dim=1).values).mean()
    std_monosemanticity = (f1_scores_per_latent.max(dim=1).values).std()

    # Populate F1 scores per concept
    K = 15 #if is_relu else 15
    for i, pos in enumerate(['Noun', 'Verb', 'Adv.', 'Adj.', 'Conj.']):
        f1_scores_per_concept[pos]['mean'] = torch.topk(f1_scores_per_latent[:,i], k=K, dim=0).values.mean().item()
        f1_scores_per_concept[pos]['std'] = torch.topk(f1_scores_per_latent[:,i], k=K, dim=0).values.std().item()

    return stable_rank_data.item(), stable_rank_latents.item(), f1_scores_per_concept, mean_monosemanticity, std_monosemanticity


# Main function
if __name__ == "__main__":

    # Load the base model (produced by train_gpt.py)
    base_model_dir = '../checkpoints/gpt'
    base_model_dict = torch.load(os.path.join(base_model_dir, 'latest_ckpt.pt'), map_location='cpu', weights_only=False)
    base_model_cfg = base_model_dict['config']

    with open(os.path.join(base_model_dir, 'grammar/PCFG.pkl'), 'rb') as f:
        pcfg = pkl.load(f)

    m = base_model_cfg.model
    gpt_cfg = GPTConfig(
        context_size=m.context_size,
        n_layer=m.n_layer,
        n_head=m.n_head,
        n_embd=m.n_embd,
        bias=m.bias,
        mlp=m.mlp,
    )
    base_model = GPT(gpt_cfg, pcfg.vocab_size)
    base_model.load_state_dict(base_model_dict['net'])
    base_model.to(device)
    base_model = base_model.eval()

    # Get the dataloader
    dataloader = get_dataloader(
        language=base_model_cfg.data.language,
        config=base_model_cfg.data.config,
        alpha=base_model_cfg.data.alpha,
        prior_type=base_model_cfg.data.prior_type,
        num_iters=base_model_cfg.data.num_iters * base_model_cfg.data.batch_size,
        max_sample_length=base_model_cfg.data.max_sample_length,
        seed=base_model_cfg.seed,
        batch_size=256,
        num_workers=0,
    )

    for sequences, seq_lengths in dataloader:
        break

    # Define per PoS masks
    pos_masks, pos_idxs = get_pos_data(sequences)

    # Get the activations
    token_activations, pos_acts = getActivations(base_model, sequences, pos_masks, pos_idxs)

    # Auto-discover all locally trained SAE directories.
    # Skip 'final/' (paper's pre-trained SAEs, incompatible with our GPT) and
    # 'scratch_*' (contaminated mixed-gamma/K runs superseded by clean tagged runs).
    _SKIP_DIRS = {'final', 'scratch_relu', 'scratch_topk'}
    sae_root = Path('../trained_saes')
    sae_dirs = sorted([
        d for d in sae_root.iterdir()
        if d.is_dir() and d.name not in _SKIP_DIRS
    ])
    if not sae_dirs:
        raise RuntimeError(
            "No trained SAEs found in trained_saes/. "
            "Run train_saes.py first (see CLAUDE.md Step 3)."
        )

    # Compile results
    results_dict = {'ReLU': {}, 'TopK': {}}
    for sae_dir in sae_dirs:
        # Use the single best-converged checkpoint per gamma/K (same logic for both
        # ReLU and TopK).  This gives one data point per hyperparameter setting on
        # the L0-NMSE tradeoff curve, which is what the paper figures show.
        ckpts_to_eval = select_checkpoints_by_hparam(sae_dir)
        print(f"Evaluating {sae_dir.name}: {len(ckpts_to_eval)} checkpoint(s) ...")

        for ckpt_path in ckpts_to_eval:
            sae_dict = torch.load(ckpt_path, map_location='cpu', weights_only=False)
            sae, sae_info = _build_sae(sae_dict, base_model_cfg)

            # Compute metrics over the population
            variance_remaining, nmse, L0, percent_dead = compute_population_metrics(token_activations, sae)

            # Compute metrics by PoS
            pos_latent_codes, pos_results = compute_pos_metrics(pos_acts, pos_masks, sae)

            # Stable rank and monosemanticity
            stable_rank_data, stable_rank_latents, f1_scores_per_concept, mean_monosemanticity, std_monosemanticity = latents_characterization(pos_latent_codes, is_relu=(sae_info['type']=='ReLU'))

            # Key: gamma value for ReLU (e.g. "0.1"), K value for TopK (e.g. "8").
            # One entry per hyperparameter setting — clean for tradeoff-curve plots.
            if sae_info['type'] == 'TopK':
                name = str(sae_info['K'])
            else:
                name = str(sae_info['gamma'])

            print(f"  {ckpt_path.name}: L0={L0:.1f}, nmse={nmse:.4f}, key={name!r}")
            entry = {
                'run_dir': str(ckpt_path),
                'variance_remaining': variance_remaining,
                'nmse': nmse,
                'L0': L0,
                'percent_dead': percent_dead,
                'stable_rank_data': stable_rank_data,
                'stable_rank_latents': stable_rank_latents,
                'mean_monosemanticity': mean_monosemanticity,
                'std_monosemanticity': std_monosemanticity,
                'per_pos_results': pos_results,
                'f1_scores': f1_scores_per_concept,
            }
            # Store gamma/K so the notebook can resolve the corrmap filename
            if sae_info['type'] == 'ReLU':
                entry['gamma'] = str(sae_info['gamma'])
            else:
                entry['K'] = str(sae_info['K'])
            results_dict[sae_info['type']][name] = entry

    # Compute and save per-PoS singular values for NMSE insets in the notebook
    per_concept_svals = {}
    for pos in pos_order:
        acts = pos_acts[pos].float()  # (n_tokens, n_embd)
        s = torch.linalg.svdvals(acts)
        per_concept_svals[pos] = s.cpu().numpy()
    with open('per_concept_acts_svals.pkl', 'wb') as f:
        pkl.dump(per_concept_svals, f)
    print("Saved per_concept_acts_svals.pkl")

    # Save results
    with open('results.pkl', 'wb') as f:
        pkl.dump(results_dict, f)
    print("Saved results.pkl")