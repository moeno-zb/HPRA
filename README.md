# HPRA: minimal MMFi-HPE reproduction

English-only code snapshot for the frozen shared base, private TokenMixer,
feature adapter, residual head, and historical route maintenance (HRM).
No sibling repository is required at runtime. Historical campaigns, figures,
papers, segmentation benchmarks, data and binary weights are excluded from
the source archive. Only the complete method is included; ablation variants
and comparative replay experiments are not supported.

## Setup

Use Python 3.11 with a compatible CUDA PyTorch/torchvision pair. Requirements
retain the original torch2.1/torchvision0.16 pairing.
The locally validated core package versions are in requirements-tested.txt.

```bash
pip install -r requirements.txt
python prepare_assets.py --source /path/to/trusted/assets
python prepare_assets.py --check
python smoke_test.py
```

An optional end-to-end small-data check executes two training stages and HRM:
`python smoke_train.py --dataset-root /data/MMFI`. Its temporary outputs are
deleted automatically and never admitted to benchmark results.

ASSETS.json lists checksums for five modality encoders and three RGB-only
bases. Supply those relative paths; the importer also accepts the original
project layout. Imported weights are actual copies, not links. Missing weights
fail explicitly. CSI is a Python pickle: load trusted assets only. Public
download availability and redistribution rights are not asserted.
Do not substitute the joint mmfi_hpe_checkpoint.pt. External unimodal weights
still require a training-data provenance audit; no-joint-pretraining is not a
guarantee of no future-modality or test-data exposure.

## Data

The exact bundled index uses E01/E02 train, E03 validation and E04 final test.
Obtain MMFi separately. RGB inputs are **17x2 keypoint NPY files**, not native
photographs. Depth uses OpenCV; LiDAR/mmWave use float64 binary point arrays
with 3/5 channels; WiFi uses MAT CSIamp. Each action has ground_truth.npy.
All index paths are relative to --dataset-root. Preprocessed inputs must match
this protocol; downloading native MMFi alone does not create RGB keypoints.

## Run

```bash
# Full sequential MIL with 5% historical replay, one maintenance epoch.
CUDA_VISIBLE_DEVICES=0 python run.py --dataset-root /data/MMFI --seed 3407 --output-dir outputs/full_hrm3407
# Regenerate a seed-specific RGB base (requires the five backbone assets).
python train_rgb_base.py --index protocol/mmfi.json --dataset-root /data/MMFI --seed 3407 --output-dir outputs/base3407
```

Repeat with seeds 3407/3408/3409 for three-seed reproduction.
The order is RGB, depth, mmWave, LiDAR, WiFi-CSI.
Ranks are fixed at 16/16/8 and H0 is retained. Ten epochs per modality, batch16,
AdamW LR1e-4. HRM updates only the matching historical private interfaces.
HRM uses 5% of each historical training set for one epoch after each new stage.
No module-disable, no-HRM, independent-target or shared-realignment mode is exposed.
To use newly regenerated
bases, invoke train.py with --base-checkpoint; these weights need not reproduce
the distributed hashes bit-for-bit. run.py verifies the reference assets.

The trainer writes final_test.json, run_config.json, stage_selection.json and
benchmark_meta.json. Compute sample SD over the three seed-wise five-modality
means, not over modality SDs.
Point-cloud inference is stochastic; use paired inference RNG for precise
checkpoint comparisons.

For a saved checkpoint, use `python evaluate_checkpoint.py --checkpoint
outputs/full_hrm3407/stage_05_wifi-csi.pth --base-checkpoint weights/base_seed3407.pth
--dataset-root /data/MMFI`. The evaluator fixes an explicit inference seed;
its point-cloud metrics need not exactly match the trainer's historical RNG.

## Scope and provenance

run.py launches the complete method. train.py exposes training/data settings;
a canonical modality prefix is allowed only for short execution checks.
SOURCE_MANIFEST.json
records original hashes before cleanup. Changes: English annotation cleanup,
local dependencies, strict base loading, and explicit missing-weight errors.
The public model entry is `hpra.HPRA`. Model state-dictionary keys and training
settings are unchanged by the naming update. The manifest retains original
source filenames, and the asset importer retains the legacy experiment path
solely to locate existing initialization weights.
Modality encoder implementations live under `encoder/{RGB,depth,mmwave,lidar,CSI}_encoder/`.
The importer also accepts the original `backbones/*_benchmark/` asset layout.
This snapshot includes X-Fi-derived components; no new blanket license is
assigned. Check upstream licenses before public code or weight distribution.
The validation checks cover small runs. Full training requires the external assets listed above.
