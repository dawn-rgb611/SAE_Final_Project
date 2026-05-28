from pathlib import Path
import json

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from models_new import SAE


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_artifacts_dir(project_dir: Path) -> Path:
    candidates = [
        project_dir / "pcfg_lm_artifacts",
        Path.cwd() / "pcfg_lm_artifacts",
        project_dir.parent / "models" / "pcfg_lm_artifacts",
    ]
    required = (
        "activations_train.pt",
        "activations_val.pt",
        "activations_test.pt",
        "lm_metadata.json",
    )
    for candidate in candidates:
        if all((candidate / name).exists() for name in required):
            return candidate

    checked = "\n".join(str(path) for path in candidates)
    raise FileNotFoundError(
        "Could not find PCFG LM activation artifacts. "
        "Run mode_activations_PCFG.py first.\n"
        f"Checked directories:\n{checked}"
    )


def evaluate_mse(model: SAE, dataloader: DataLoader, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total_examples = 0
    with torch.no_grad():
        for (x,) in dataloader:
            x = x.to(device)
            x_hat = model(x)
            batch_loss = F.mse_loss(x_hat, x, reduction="sum")
            total_loss += batch_loss.item()
            total_examples += x.shape[0]
    return total_loss / max(total_examples, 1)


def train_sae(
    model: SAE,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    epochs: int,
    lr: float,
    weight_decay: float,
    l1_coeff: float,
    device: torch.device,
) -> dict:
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen_examples = 0
        for (x,) in train_loader:
            x = x.to(device)
            x_hat, z = model(x, return_hidden=True)
            recon_loss = F.mse_loss(x_hat, x)
            sparsity_loss = z.abs().mean()
            loss = recon_loss + l1_coeff * sparsity_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += recon_loss.item() * x.shape[0]
            seen_examples += x.shape[0]

        train_mse = running_loss / max(seen_examples, 1)
        val_mse = evaluate_mse(model, val_loader, device)
        history.append({"epoch": epoch, "train_mse": train_mse, "val_mse": val_mse})
        print(
            f"{model.sae_type.upper()} epoch {epoch:02d}/{epochs}: "
            f"train_mse={train_mse:.6f}, val_mse={val_mse:.6f}, l1={l1_coeff:.4g}"
        )

    return {"history": history}


def main():
    project_dir = Path(__file__).resolve().parent
    artifacts_dir = resolve_artifacts_dir(project_dir)

    relu_ckpt_dir = project_dir / "relu_check_point_pcfg_lm"
    topk_ckpt_dir = project_dir / "topk_check_point_pcfg_lm"
    relu_ckpt_dir.mkdir(parents=True, exist_ok=True)
    topk_ckpt_dir.mkdir(parents=True, exist_ok=True)

    seed = 42
    torch.manual_seed(seed)
    device = get_device()

    train_x = torch.load(artifacts_dir / "activations_train.pt", map_location="cpu")
    val_x = torch.load(artifacts_dir / "activations_val.pt", map_location="cpu")
    test_x = torch.load(artifacts_dir / "activations_test.pt", map_location="cpu")
    lm_meta = json.loads((artifacts_dir / "lm_metadata.json").read_text(encoding="utf-8"))

    input_dim = train_x.shape[1]
    width = input_dim * 8
    topk_k = 32
    batch_size = 1024
    epochs = 20
    lr = 3e-4
    weight_decay = 0.0
    relu_l1_coeff = 1.0

    train_loader = DataLoader(TensorDataset(train_x), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_x), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(TensorDataset(test_x), batch_size=batch_size, shuffle=False)

    # Same initialization so architecture is the main variable.
    base_model = SAE(dimin=input_dim, width=width, sae_type="relu")
    base_state = base_model.state_dict()

    relu_sae = SAE(dimin=input_dim, width=width, sae_type="relu")
    relu_sae.load_state_dict(base_state)

    topk_sae = SAE(dimin=input_dim, width=width, sae_type="topk", kval_topk=topk_k)
    topk_sae.load_state_dict(base_state)

    relu_stats = train_sae(
        relu_sae,
        train_loader,
        val_loader,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
        l1_coeff=relu_l1_coeff,
        device=device,
    )
    topk_stats = train_sae(
        topk_sae,
        train_loader,
        val_loader,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
        l1_coeff=0.0,
        device=device,
    )

    relu_test_mse = evaluate_mse(relu_sae, test_loader, device)
    topk_test_mse = evaluate_mse(topk_sae, test_loader, device)

    relu_ckpt_path = relu_ckpt_dir / "model.pt"
    topk_ckpt_path = topk_ckpt_dir / "model.pt"
    torch.save(relu_sae.state_dict(), relu_ckpt_path)
    torch.save(topk_sae.state_dict(), topk_ckpt_path)

    summary = {
        "settings": {
            "seed": seed,
            "dataset": "Residual activations from mode_activations_PCFG.py",
            "n_train_rows": int(train_x.shape[0]),
            "n_val_rows": int(val_x.shape[0]),
            "n_test_rows": int(test_x.shape[0]),
            "input_dim": input_dim,
            "width": width,
            "topk_k": topk_k,
            "batch_size": batch_size,
            "epochs": epochs,
            "lr": lr,
            "weight_decay": weight_decay,
            "relu_l1_coeff": relu_l1_coeff,
            "device": str(device),
            "artifacts_dir": str(artifacts_dir),
            "lm_metadata": lm_meta,
        },
        "relu": {"test_mse": relu_test_mse, "history": relu_stats["history"]},
        "topk": {"test_mse": topk_test_mse, "history": topk_stats["history"]},
    }

    summary_path = project_dir / "training_summary_pcfg_lm.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with (relu_ckpt_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump({"test_mse": relu_test_mse, "history": relu_stats["history"]}, f, indent=2)
    with (topk_ckpt_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump({"test_mse": topk_test_mse, "history": topk_stats["history"]}, f, indent=2)

    print(f"Loaded activation splits from {artifacts_dir}")
    print(
        f"Activation tensor shapes: train={tuple(train_x.shape)}, val={tuple(val_x.shape)}, test={tuple(test_x.shape)}"
    )
    print(f"Saved ReLU SAE checkpoint to {relu_ckpt_path}")
    print(f"Saved TopK SAE checkpoint to {topk_ckpt_path}")
    print(f"Saved summary to {summary_path}")
    print(f"Final test MSE: ReLU={relu_test_mse:.6f}, TopK={topk_test_mse:.6f}")


if __name__ == "__main__":
    main()
