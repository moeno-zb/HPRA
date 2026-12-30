"""Complete HPRA model for MMFi-HPE."""

import torch
import torch.nn.functional as F
from torch import nn

from incremental_adapter import Adapter, MODALITY_ORDER
from X_Fi import X_Fi


class LowRankHeadResidual(nn.Module):
    def __init__(self, dim=512, rank=8, outputs=51):
        super().__init__()
        self.down = nn.Linear(dim, rank)
        self.up = nn.Linear(rank, outputs)
        nn.init.zeros_(self.up.weight); nn.init.zeros_(self.up.bias)

    def forward(self, embedding):
        residual = self.up(F.gelu(self.down(embedding.mean(dim=1))))
        return residual.view(residual.shape[0], 17, 3)


class TokenMixerInterfaceAdapter(nn.Module):
    """LN-conditioned low-rank adapter that also mixes neighbouring tokens."""
    def __init__(self, dim=512, rank=16, kernel_size=3):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.down = nn.Linear(dim, rank, bias=False)
        self.mix = nn.Conv1d(rank, rank, kernel_size, padding=kernel_size // 2,
                             groups=rank, bias=False)
        self.up = nn.Linear(rank, dim, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, tokens):
        hidden = F.gelu(self.down(self.norm(tokens))).transpose(1, 2)
        hidden = self.mix(hidden).transpose(1, 2)
        return tokens + self.up(F.gelu(hidden))


class HPRA(nn.Module):
    """Frozen base with rank-16 mixer/adapter and rank-8 residual head."""
    def __init__(self, base_checkpoint):
        super().__init__()
        self.base = X_Fi()
        state = torch.load(base_checkpoint, map_location="cpu")
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        self.base.load_state_dict(state, strict=True)
        for parameter in self.base.parameters():
            parameter.requires_grad = False
        # Preserve full-method state-dictionary keys and initialization order.
        self.interface_adapters = nn.ModuleDict()
        self.base_adapters = nn.ModuleDict()
        self.head_residuals = nn.ModuleDict()

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def add_modality(self, modality):
        if modality not in MODALITY_ORDER:
            raise ValueError(f"Unknown modality: {modality}")
        if modality in self.base_adapters:
            return
        device = next(self.base.parameters()).device
        self.interface_adapters[modality] = TokenMixerInterfaceAdapter(rank=16).to(device)
        self.base_adapters[modality] = Adapter(512, bottleneck=16).to(device)
        self.head_residuals[modality] = LowRankHeadResidual(rank=8).to(device)

    def set_train_stage(self, modality):
        """Train only the selected current or historical private route."""
        self.add_modality(modality)
        for parameter in self.parameters():
            parameter.requires_grad = False
        for collection in (self.interface_adapters, self.base_adapters, self.head_residuals):
            for parameter in collection[modality].parameters():
                parameter.requires_grad = True

    def _fuse(self, feature, flags):
        fusion = self.base.X_Fusion_block; active = sum(flags)
        parts = list(feature.chunk(active, dim=1)); kvs, idx = [], 0
        for enabled, layer in zip(flags, fusion.kv_layers):
            if enabled: kvs.append(layer(parts[idx])); idx += 1
        embedding = fusion.cross_modal_transformer(feature, flags)
        for _ in range(fusion.depth):
            embedding = fusion.cross_attention_transformers(embedding, kvs, flags)
            embedding = fusion.cross_modal_transformer(embedding, flags)
        return embedding

    def forward(self, rgb, depth, mmwave, lidar, wifi, flags):
        active = [m for m, enabled in zip(MODALITY_ORDER, flags) if enabled]
        if len(active) != 1:
            raise ValueError("HPRA requires exactly one modality")
        modality = active[0]
        self.add_modality(modality)
        raw = list(self.base.feature_extractor(rgb, depth, mmwave, lidar, wifi, flags))
        raw[0] = self.interface_adapters[modality](raw[0])
        projected = self.base.linear_projector(raw, lidar, flags)
        adapted = self.base_adapters[modality](projected)
        embedding = self._fuse(adapted, flags)
        return self.base.X_Fusion_block.regression_head(embedding) + self.head_residuals[modality](embedding)
