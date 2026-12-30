"""Train a leak-controlled RGB-only X-Fi base without a joint checkpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from X_Fi import X_Fi
from data import SingleModDataset, evaluate, make_collate, make_inputs, set_seed


HERE = Path(__file__).resolve().parent
RGB_FLAGS = [True, False, False, False, False]
WEIGHT_FILES = ["encoder/RGB_encoder/RGB_Resnet18.pt",
    "encoder/depth_encoder/depth_Resnet18.pt",
    "encoder/mmwave_encoder/mmwave_all_random_TD.pt",
    "encoder/lidar_encoder/lidar_all_random.pt",
    "encoder/CSI_encoder/protocol3_random_1.pkl"]


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def loader(entries, root, batch, shuffle, seed):
    return DataLoader(SingleModDataset(entries, root, "rgb"), batch_size=batch,
        shuffle=shuffle, num_workers=2, pin_memory=True, collate_fn=make_collate("rgb"),
        generator=torch.Generator().manual_seed(seed))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", required=True); p.add_argument("--dataset-root", required=True)
    p.add_argument("--output-dir", required=True); p.add_argument("--seed", type=int, required=True)
    p.add_argument("--epochs", type=int, default=10); p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4); p.add_argument("--weight-decay", type=float, default=1e-4)
    a = p.parse_args(); set_seed(a.seed); os.chdir(HERE)
    index_path, root, output = Path(a.index).resolve(), Path(a.dataset_root).resolve(), Path(a.output_dir).resolve()
    index = json.loads(index_path.read_text()); split = index["modalities"]["rgb"]
    if not all(name in split for name in ("train", "val", "test")):
        raise RuntimeError("Clean train/val/test splits are required")
    output.mkdir(parents=True, exist_ok=True)
    config = vars(a).copy(); config.update({"index": str(index_path), "dataset_root": str(root),
        "output_dir": str(output), "initialization": "single-modality backbone files + random shared X-Fi layers",
        "joint_multimodal_checkpoint_used": False,
        "weight_sha256": {path: digest(HERE/path) for path in WEIGHT_FILES}})
    (output/"run_config.json").write_text(json.dumps(config, indent=2))
    train = loader(split["train"], root, a.batch_size, True, a.seed)
    val = loader(split["val"], root, a.batch_size, False, a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = X_Fi().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    checkpoint = output/"rgb_base.pth"; history = []; best = float("inf")
    for epoch in range(1, a.epochs + 1):
        model.train(); total = 0.0
        for data, labels in train:
            data, labels = data.to(device), labels.to(device=device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            pred = model(*make_inputs("rgb", data, device), RGB_FLAGS).float()
            loss = torch.nn.functional.mse_loss(pred, labels)
            loss.backward(); optimizer.step(); total += loss.item() * data.size(0)
        _, val_mpjpe, val_pa = evaluate(model, val, "rgb", RGB_FLAGS, device)
        row = {"epoch": epoch, "train_mse": total/len(train.dataset),
               "val_mpjpe": float(val_mpjpe), "val_pampjpe": float(val_pa)}
        history.append(row); print(f"[rgb-base] epoch={epoch:02d} train_mse={row['train_mse']:.8f} val_mpjpe={val_mpjpe:.8f}", flush=True)
        if val_mpjpe < best:
            best = float(val_mpjpe); torch.save(model.state_dict(), checkpoint)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    best_row = min(history, key=lambda x: x["val_mpjpe"])
    result = {"best_val_mpjpe": best, "best_epoch": best_row["epoch"],
              "checkpoint": str(checkpoint), "checkpoint_sha256": digest(checkpoint)}
    (output/"history.json").write_text(json.dumps(history,indent=2)); (output/"result.json").write_text(json.dumps(result,indent=2))
    print(f"[complete] rgb_base best_val_mpjpe={best:.8f}", flush=True)


if __name__ == "__main__":
    main()
