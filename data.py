import argparse
import copy
import json
import os
import random
from pathlib import PurePosixPath

import cv2
import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.data import Subset

from evaluate import error
from incremental_adapter import MODALITY_ORDER


ROOT = ""
DEFAULT_INDEX = ""
DEFAULT_BASE_CKPT = "weights/rgb_stage01.pth"

class SingleModDataset(Dataset):
    def __init__(self, entries, root, modality):
        self.entries = entries
        self.root = root
        self.modality = modality

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        rel_path, _ = self.entries[idx]
        rel_path = PurePosixPath(rel_path)
        scene, subject, action, _, frame_file = rel_path.parts
        frame_idx = int(frame_file.split(".")[0].replace("frame", "")) - 1
        gt_path = os.path.join(self.root, scene, subject, action, "ground_truth.npy")
        gt = np.load(gt_path)[frame_idx]

        abs_path = os.path.join(self.root, scene, subject, action, self.modality, frame_file)
        if self.modality == "rgb":
            data = np.load(abs_path)
        elif self.modality == "depth":
            data = cv2.imread(abs_path)
        elif self.modality == "lidar":
            with open(abs_path, "rb") as f:
                data = np.frombuffer(f.read(), dtype=np.float64).copy().reshape(-1, 3)
        elif self.modality == "mmwave":
            with open(abs_path, "rb") as f:
                data = np.frombuffer(f.read(), dtype=np.float64).copy().reshape(-1, 5)
        elif self.modality == "wifi-csi":
            data = sio.loadmat(abs_path)["CSIamp"]
            data[np.isinf(data)] = np.nan
            for i in range(data.shape[-1]):
                temp_col = data[:, :, i]
                nan_num = np.count_nonzero(temp_col != temp_col)
                if nan_num != 0:
                    temp_not_nan_col = temp_col[temp_col == temp_col]
                    temp_col[np.isnan(temp_col)] = temp_not_nan_col.mean()
            data = np.array((data - np.min(data)) / (np.max(data) - np.min(data)))
        else:
            raise ValueError(self.modality)
        return data, gt


def make_collate(modality):
    def collate(batch):
        labels = torch.FloatTensor(np.array([x[1] for x in batch]))
        if modality == "rgb":
            data = torch.FloatTensor(np.array([x[0] for x in batch]))
        elif modality == "depth":
            data = torch.FloatTensor(np.array([x[0] for x in batch])).permute(0, 3, 1, 2)
        elif modality in ["lidar", "mmwave"]:
            data = torch.nn.utils.rnn.pad_sequence([torch.from_numpy(x[0]).float() for x in batch]).permute(1, 0, 2)
        elif modality == "wifi-csi":
            data = torch.FloatTensor(np.array([x[0] for x in batch]))
        else:
            raise ValueError(modality)
        return data, labels

    return collate


def make_inputs(modality, data, device):
    rgb = torch.zeros(data.size(0), 17, 2, device=device)
    depth = torch.zeros(data.size(0), 3, 480, 640, device=device)
    mmwave = torch.zeros(data.size(0), 1, 5, device=device)
    lidar = torch.zeros(data.size(0), 1, 3, device=device)
    wifi = torch.zeros(data.size(0), 3, 114, 10, device=device)
    if modality == "rgb":
        rgb = data
    elif modality == "depth":
        depth = data
    elif modality == "mmwave":
        mmwave = data
    elif modality == "lidar":
        lidar = data
    elif modality == "wifi-csi":
        wifi = data
    return rgb, depth, mmwave, lidar, wifi


def evaluate(model, loader, modality, flags, device):
    model.eval()
    mse_sum = 0.0
    pred_list = []
    gt_list = []
    with torch.no_grad():
        for data, labels in loader:
            data = data.to(device)
            labels = labels.to(device=device, dtype=torch.float32)
            rgb, depth, mmwave, lidar, wifi = make_inputs(modality, data, device)
            outputs = model(rgb, depth, mmwave, lidar, wifi, flags).to(device=device, dtype=torch.float32)
            mse_sum += torch.nn.functional.mse_loss(outputs, labels, reduction="sum").item()
            pred_list.append(outputs.detach().cpu().numpy())
            gt_list.append(labels.detach().cpu().numpy())
    preds = np.concatenate(pred_list, axis=0)
    gts = np.concatenate(gt_list, axis=0)
    mpjpe, pampjpe = error(preds, gts)
    return mse_sum / len(loader.dataset), mpjpe, pampjpe


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
