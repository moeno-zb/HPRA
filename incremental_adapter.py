import os
import math

import torch
from torch import nn
import torch.nn.functional as F

from X_Fi import X_Fi


MODALITY_ORDER = ["rgb", "depth", "mmwave", "lidar", "wifi-csi"]


class Adapter(nn.Module):
    def __init__(
        self,
        d_model,
        bottleneck=8,
        dropout=0.0,
        adapter_scalar="learnable_scalar",
        adapter_layernorm_option="none",
        d_model_2=None,
        adapter_in_adapter=False,
        adapter_inner_bottleneck=None,
    ):
        super().__init__()
        self.down_size = bottleneck
        self.adapter_layernorm_option = adapter_layernorm_option

        self.adapter_layer_norm_before = None
        if adapter_layernorm_option in ("in", "out"):
            self.adapter_layer_norm_before = nn.LayerNorm(d_model)

        if adapter_scalar == "learnable_scalar":
            self.scale = nn.Parameter(torch.ones(1))
        else:
            self.scale = float(adapter_scalar)

        self.down_proj = nn.Linear(d_model, bottleneck)
        self.middle_proj = None
        if adapter_in_adapter:
            inner_bottleneck = adapter_inner_bottleneck or max(1, bottleneck // 2)
            self.middle_proj = Adapter(
                bottleneck,
                bottleneck=inner_bottleneck,
                dropout=dropout,
                adapter_scalar=adapter_scalar,
                adapter_layernorm_option=adapter_layernorm_option,
                d_model_2=None,
                adapter_in_adapter=False,
            )
        self.up_proj = nn.Linear(bottleneck, d_model if d_model_2 is None else d_model_2)
        self.dropout = nn.Dropout(dropout)

        with torch.no_grad():
            nn.init.kaiming_uniform_(self.down_proj.weight, a=5 ** 0.5)
            nn.init.zeros_(self.up_proj.weight)
            nn.init.zeros_(self.down_proj.bias)
            nn.init.zeros_(self.up_proj.bias)

    def set_middle_layer(self, layer):
        self.middle_proj = layer

    def forward(self, x, add_residual=True, residual=None):
        residual = x if residual is None else residual

        if self.adapter_layernorm_option == "in":
            x = self.adapter_layer_norm_before(x)

        down = self.down_proj(x)
        if self.middle_proj is not None:
            down = self.middle_proj(down)
        up = self.up_proj(self.dropout(down)) * self.scale

        if self.adapter_layernorm_option == "out":
            up = self.adapter_layer_norm_before(up)

        return up + residual if add_residual else up
