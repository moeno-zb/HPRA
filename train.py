"""Sequential full HPRA training with historical-route maintenance."""
import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from hpra import HPRA
from incremental_adapter import MODALITY_ORDER
from data import (DEFAULT_BASE_CKPT, DEFAULT_INDEX, ROOT,
    SingleModDataset, evaluate, make_collate, make_inputs, set_seed)
from resource_utils import latency_from_batches, parameter_counts, peak_memory, reset_peak_memory

FORBIDDEN_JOINT_SHA256 = {
    "fb9fe122e6a2b14e2e42fcd43019e499979c52f074b9f3e8cb5587761678ae59",
}


def sha256_file(path):
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reject_joint_checkpoint(path):
    path = Path(path)
    digest = sha256_file(path)
    if path.name == "mmfi_hpe_checkpoint.pt" or digest in FORBIDDEN_JOINT_SHA256:
        raise RuntimeError(f"Joint multimodal checkpoint is forbidden: {path} ({digest})")
    return digest


def loader(dataset, modality, batch_size, shuffle, seed):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=2,
        pin_memory=True, collate_fn=make_collate(modality), generator=torch.Generator().manual_seed(seed))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", required=True); parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--base-checkpoint", default=DEFAULT_BASE_CKPT); parser.add_argument("--modalities", nargs="+", default=MODALITY_ORDER)
    parser.add_argument("--epochs", type=int, default=10); parser.add_argument("--batch-size", type=int, default=16); parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=3407, help="model-side seed: init and dropout");
    parser.add_argument("--data-seed", type=int, default=None,
                        help="sampling-side seed: replay subset/order, loader shuffling, augmentation; defaults to --seed"); parser.add_argument("--output-dir", required=True)
    parser.add_argument("--experiment-label", default="hpra")
    parser.add_argument("--selection-split", choices=("val",), default="val",
                        help="Checkpoint selection uses validation only.")
    args = parser.parse_args(); started = time.time()
    # Full method only: fixed private interfaces and 5% HRM for one epoch.
    args.private_replay_ratio = 0.05
    args.private_replay_epochs = 1
    args.private_replay_lr = None
    if args.modalities != MODALITY_ORDER[:len(args.modalities)] or len(args.modalities) < 2:
        parser.error("Use the canonical modality order (a prefix is allowed for smoke tests)")
    data_seed = args.seed if args.data_seed is None else args.data_seed
    args.data_seed = data_seed
    args.index = str(Path(args.index).resolve())
    args.dataset_root = str(Path(args.dataset_root).resolve())
    args.base_checkpoint = str(Path(args.base_checkpoint).resolve())
    args.output_dir = str(Path(args.output_dir).resolve())
    base_sha256 = reject_joint_checkpoint(args.base_checkpoint)
    os.chdir(HERE); set_seed(data_seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    with open(args.index) as handle: index = json.load(handle)
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)  # model init follows --seed only
    model = HPRA(args.base_checkpoint).to(device)
    reset_peak_memory(device)
    run_config = vars(args).copy()
    run_config["base_checkpoint_sha256"] = base_sha256
    run_config["joint_multimodal_checkpoint_used"] = False
    with open(output / "run_config.json", "w") as handle: json.dump(run_config, handle, indent=2)
    rows, best, tests, validations, train_sets, stage_meta, trainable_audit = [], {}, {}, {}, {}, [], []
    for stage, modality in enumerate(args.modalities, 1):
        seed = data_seed + stage
        train_set = SingleModDataset(index["modalities"][modality]["train"], args.dataset_root, modality)
        train_sets[modality] = train_set
        train_loader = loader(train_set, modality, args.batch_size, True, seed)
        tests[modality] = loader(SingleModDataset(index["modalities"][modality]["test"], args.dataset_root, modality), modality, args.batch_size, False, seed)
        selection_entries = index["modalities"][modality].get(args.selection_split)
        if not selection_entries:
            raise ValueError(f"Missing {args.selection_split} split for {modality}; supply an independent validation split")
        selection_loader = loader(SingleModDataset(selection_entries, args.dataset_root, modality), modality, args.batch_size, False, seed)
        validations[modality] = selection_loader
        model.set_train_stage(modality)
        trainable_names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
        trainable_audit.append({"stage": stage, "modality": modality, "names": trainable_names,
                                "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)})
        print(f"[trainable][{stage}:{modality}] tensors={len(trainable_names)} parameters={trainable_audit[-1]['parameters']}", flush=True)
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=1e-4)
        flags = [m == modality for m in MODALITY_ORDER]; best_mpjpe, best_epoch = float("inf"), 0
        checkpoint = output / f"stage_{stage:02d}_{modality}.pth"
        for epoch in range(1, args.epochs + 1):
            model.train(); total = 0.0
            for data, labels in train_loader:
                data, labels = data.to(device), labels.to(device=device, dtype=torch.float32)
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.mse_loss(model(*make_inputs(modality, data, device), flags).float(), labels)
                loss.backward(); optimizer.step(); total += loss.item() * data.size(0)
            _, mpjpe, _ = evaluate(model, selection_loader, modality, flags, device)
            print(f"[hpra][{stage}:{modality}] epoch={epoch:02d} mse={total/len(train_set):.8f} val_mpjpe={mpjpe:.8f}", flush=True)
            if mpjpe < best_mpjpe:
                best_mpjpe, best_epoch = float(mpjpe), epoch
                torch.save(model.state_dict(), checkpoint)
        model.load_state_dict(torch.load(checkpoint, map_location=device))
        private_replay_meta = []
        if stage > 1 and args.private_replay_ratio > 0.0 and args.private_replay_epochs > 0:
            # Replay must not perturb the random initialization of modalities
            # arriving at later stages. Preserve all process RNG streams so
            # the intervention changes learned historical paths only.
            python_rng_state = random.getstate()
            numpy_rng_state = np.random.get_state()
            torch_rng_state = torch.get_rng_state()
            cuda_rng_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            # Capacity-matched replay: no connector or shared parameter is
            # introduced. Each historical private path is calibrated only on
            # its own deterministic training subset.
            for seen_idx, seen in enumerate(args.modalities[: stage - 1]):
                replay_count = max(1, int(len(train_sets[seen]) * args.private_replay_ratio))
                generator = torch.Generator().manual_seed(data_seed + 10000 * stage + seen_idx)
                chosen = torch.randperm(len(train_sets[seen]), generator=generator)[:replay_count].tolist()
                replay_loader = loader(
                    Subset(train_sets[seen], chosen), seen, args.batch_size, True,
                    data_seed + 100000 * stage + seen_idx,
                )
                model.set_train_stage(seen)
                replay_optimizer = torch.optim.AdamW(
                    (p for p in model.parameters() if p.requires_grad),
                    lr=args.private_replay_lr if args.private_replay_lr is not None else args.lr,
                    weight_decay=1e-4,
                )
                flags_seen = [m == seen for m in MODALITY_ORDER]
                for replay_epoch in range(1, args.private_replay_epochs + 1):
                    model.train(); replay_total = 0.0
                    for data, labels in replay_loader:
                        data, labels = data.to(device), labels.to(device=device, dtype=torch.float32)
                        replay_optimizer.zero_grad(set_to_none=True)
                        prediction = model(*make_inputs(seen, data, device), flags_seen).float()
                        replay_loss = torch.nn.functional.mse_loss(prediction, labels)
                        replay_loss.backward(); replay_optimizer.step()
                        replay_total += replay_loss.item() * data.size(0)
                    replay_value = replay_total / max(1, len(replay_loader.dataset))
                    private_replay_meta.append({"modality": seen, "epoch": replay_epoch,
                                                "samples": replay_count, "mse": replay_value})
                    print(
                        f"[private-replay][{stage}:{modality}] historical={seen} "
                        f"epoch={replay_epoch}/{args.private_replay_epochs} samples={replay_count} "
                        f"mse={replay_value:.8f}", flush=True,
                    )
            # The stage artifact must include replay-calibrated historical paths.
            torch.save(model.state_dict(), checkpoint)
            random.setstate(python_rng_state)
            np.random.set_state(numpy_rng_state)
            torch.set_rng_state(torch_rng_state)
            if cuda_rng_state is not None:
                torch.cuda.set_rng_state_all(cuda_rng_state)
        stage_meta.append({"stage": stage, "modality": modality, "best_epoch": best_epoch, "best_current_mpjpe": best_mpjpe,
                           "private_replay": private_replay_meta})
        for seen in args.modalities[:stage]:
            seen_flags = [m == seen for m in MODALITY_ORDER]
            mse, mpjpe, pa = evaluate(model, validations[seen], seen, seen_flags, device)
            best[seen] = min(best.get(seen, float("inf")), float(mpjpe))
            rows.append({"stage":stage,"current_modality":modality,"eval_modality":seen,"val_mse":float(mse),"val_mpjpe":float(mpjpe),"val_pampjpe":float(pa)})
            print(f"[eval][{stage}] {seen} mpjpe={mpjpe:.8f}", flush=True)
        with open(output / "seen_modalities_val.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
        with open(output / "stage_selection.json", "w") as handle: json.dump(stage_meta, handle, indent=2)
    final_val = [row for row in rows if row["stage"] == len(args.modalities)]
    with open(output / "forgetting_val.json", "w") as handle:
        json.dump([{"modality":row["eval_modality"],"forgetting_mpjpe":row["val_mpjpe"]-best[row["eval_modality"]]} for row in final_val], handle, indent=2)
    final_test = []
    for modality in args.modalities:
        flags = [m == modality for m in MODALITY_ORDER]
        mse, mpjpe, pa = evaluate(model, tests[modality], modality, flags, device)
        final_test.append({"modality": modality, "test_mse": float(mse),
                           "test_mpjpe": float(mpjpe), "test_pampjpe": float(pa)})
        print(f"[final-test] {modality} mpjpe={mpjpe:.8f}", flush=True)
    mean_test = sum(row["test_mpjpe"] for row in final_test) / len(final_test)
    with open(output / "final_test.json", "w") as handle:
        json.dump({"per_modality": final_test, "mean_mpjpe": mean_test}, handle, indent=2)
    training_wall_clock_hours = (time.time() - started) / 3600
    latency = {}
    model.eval()
    for modality in args.modalities:
        flags = [m == modality for m in MODALITY_ORDER]
        def batches(loader=tests[modality], name=modality, active_flags=flags):
            for data, _ in loader:
                data = data.to(device)
                yield ((*make_inputs(name, data, device), active_flags), data.shape[0])
        latency[modality] = latency_from_batches(lambda *values: model(*values), batches(), device)
    counts = parameter_counts(model)
    resources = {**counts, "deployed_total_parameters": counts["total_parameters"],
                 "max_trainable_parameters": max(row["parameters"] for row in trainable_audit),
                 **peak_memory(device), "training_wall_clock_hours": training_wall_clock_hours,
                 "wall_clock_hours": (time.time() - started) / 3600, "inference": latency}
    with open(output / "resource_metrics.json", "w") as handle: json.dump(resources, handle, indent=2)
    forgetting = json.loads((output / "forgetting_val.json").read_text())
    meta = {"benchmark_version": "mil-v1.0-clean", "dataset": "mmfi_hpe",
            "method": args.experiment_label, "seed": args.seed, "data_seed": args.data_seed, "status": "complete",
            "primary_metric": mean_test,
            "per_modality": {row["modality"]: row["test_mpjpe"] for row in final_test},
            "average_forgetting": sum(row["forgetting_mpjpe"] for row in forgetting) / len(forgetting),
            "config": run_config, "config_path": str(output / "run_config.json"),
            "trainable_parameter_audit": trainable_audit,
            "checkpoint_provenance": [{"kind": "seed-specific RGB-only base",
                                       "path": args.base_checkpoint, "sha256": base_sha256}],
            "joint_multimodal_checkpoint_used": False, "resource_metrics": resources,
            "gpu_hours": resources["wall_clock_hours"]}
    with open(output / "benchmark_meta.json", "w") as handle: json.dump(meta, handle, indent=2)
    print(f"[complete] final_test_mean_mpjpe={mean_test:.8f}", flush=True)


if __name__ == "__main__": main()
