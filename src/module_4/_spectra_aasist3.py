from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Wav2Vec2Config, Wav2Vec2Model

# Exact architecture config of facebook/wav2vec2-xls-r-300m so the backbone
# instantiates offline in <0.1s without triggering a duplicate 1.2 GB download
# before `model.safetensors` overwrites every parameter.
_XLSR_300M_CONFIG: Dict[str, Any] = {
    "activation_dropout": 0.0,
    "apply_spec_augment": False,
    "attention_dropout": 0.1,
    "bos_token_id": 1,
    "codevector_dim": 768,
    "contrastive_logits_temperature": 0.1,
    "conv_bias": True,
    "conv_dim": [512, 512, 512, 512, 512, 512, 512],
    "conv_kernel": [10, 3, 3, 3, 3, 2, 2],
    "conv_stride": [5, 2, 2, 2, 2, 2, 2],
    "ctc_loss_reduction": "sum",
    "ctc_zero_infinity": False,
    "diversity_loss_weight": 0.1,
    "do_stable_layer_norm": True,
    "eos_token_id": 2,
    "feat_extract_activation": "gelu",
    "feat_extract_dropout": 0.0,
    "feat_extract_norm": "layer",
    "feat_proj_dropout": 0.1,
    "feat_quantizer_dropout": 0.0,
    "final_dropout": 0.0,
    "gradient_checkpointing": False,
    "hidden_act": "gelu",
    "hidden_dropout": 0.1,
    "hidden_size": 1024,
    "initializer_range": 0.02,
    "intermediate_size": 4096,
    "layer_norm_eps": 1e-5,
    "layerdrop": 0.1,
    "mask_feature_length": 10,
    "mask_feature_prob": 0.0,
    "mask_time_length": 10,
    "mask_time_prob": 0.075,
    "model_type": "wav2vec2",
    "num_attention_heads": 16,
    "num_codevector_groups": 2,
    "num_codevectors_per_group": 320,
    "num_conv_pos_embedding_groups": 16,
    "num_conv_pos_embeddings": 128,
    "num_feat_extract_layers": 7,
    "num_hidden_layers": 24,
    "num_negatives": 100,
    "pad_token_id": 0,
    "proj_codevector_dim": 768,
    "use_weighted_layer_sum": False,
}


class KANLinear(nn.Module):
    """Kolmogorov-Arnold B-spline linear projection used in Spectra-AASIST3 (Apache-2.0)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 16,
        spline_order: int = 4,
        enable_standalone_scale_spline: bool = True,
        base_activation: Any = nn.PReLU,
        grid_range: Optional[List[int]] = None,
    ) -> None:
        super().__init__()
        if grid_range is None:
            grid_range = [-1, 1]
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.enable_standalone_scale_spline = enable_standalone_scale_spline

        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = (
            torch.arange(-spline_order, grid_size + spline_order + 1, dtype=torch.float32) * h
            + grid_range[0]
        ).expand(in_features, -1).contiguous()
        self.register_buffer("grid", grid)

        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.spline_weight = nn.Parameter(
            torch.empty(out_features, in_features, grid_size + spline_order)
        )
        if enable_standalone_scale_spline:
            self.spline_scaler = nn.Parameter(torch.empty(out_features, in_features))

        self.base_activation = base_activation()

    def b_splines(self, x: torch.Tensor) -> torch.Tensor:
        grid: torch.Tensor = self.grid
        x = x.unsqueeze(-1)
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            bases = (
                (x - grid[:, : -(k + 1)])
                / (grid[:, k:-1] - grid[:, : -(k + 1)])
                * bases[:, :, :-1]
            ) + (
                (grid[:, k + 1 :] - x)
                / (grid[:, k + 1 :] - grid[:, 1:(-k)])
                * bases[:, :, 1:]
            )
        return bases.contiguous()

    @property
    def scaled_spline_weight(self) -> torch.Tensor:
        return self.spline_weight * (
            self.spline_scaler.unsqueeze(-1)
            if self.enable_standalone_scale_spline
            else 1.0
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_shape = x.shape
        x = x.reshape(-1, self.in_features)
        base_output = F.linear(self.base_activation(x), self.base_weight)
        spline_output = F.linear(
            self.b_splines(x).view(x.size(0), -1),
            self.scaled_spline_weight.reshape(self.out_features, -1),
        )
        output = base_output + spline_output
        return output.view(*original_shape[:-1], self.out_features)


class _Wav2Vec2XLSRFrontend(nn.Module):
    def __init__(self, normalize_waveform: bool = False) -> None:
        super().__init__()
        self.normalize_waveform = normalize_waveform
        cfg = Wav2Vec2Config(**_XLSR_300M_CONFIG)
        self.model = Wav2Vec2Model(cfg)
        self.model.masked_spec_embed = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.squeeze(-1)
        if self.normalize_waveform:
            x = x / (torch.max(torch.abs(x), dim=1, keepdim=True)[0] + 1e-8)
        outputs = self.model(
            x,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
        )
        return outputs.last_hidden_state


class _MLPBridge(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        n_layers: int = 1,
    ) -> None:
        super().__init__()
        act_fn = nn.SELU()
        layers: List[nn.Module] = []
        for i in range(n_layers):
            in_dim = input_dim if i == 0 else hidden_dim
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(act_fn)
            layers.append(nn.Dropout(dropout) if dropout > 0 else nn.Identity())
        layers.append(nn.Linear(hidden_dim, output_dim))
        layers.append(nn.Dropout(dropout) if dropout > 0 else nn.Identity())
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class _HtrgGraphAttentionLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, temperature: float = 1.0) -> None:
        super().__init__()
        self.proj_type1 = KANLinear(in_dim, in_dim)
        self.proj_type2 = KANLinear(in_dim, in_dim)
        self.att_proj = KANLinear(in_dim, out_dim)
        self.att_projM = KANLinear(in_dim, out_dim)
        self.proj_with_att = KANLinear(in_dim, out_dim)
        self.proj_without_att = KANLinear(in_dim, out_dim)
        self.proj_with_attM = KANLinear(in_dim, out_dim)
        self.proj_without_attM = KANLinear(in_dim, out_dim)

        self.att_weight11 = nn.Parameter(torch.empty(out_dim, 1))
        self.att_weight22 = nn.Parameter(torch.empty(out_dim, 1))
        self.att_weight12 = nn.Parameter(torch.empty(out_dim, 1))
        self.att_weightM = nn.Parameter(torch.empty(out_dim, 1))
        self.bn = nn.BatchNorm1d(out_dim)
        self.input_drop = nn.Dropout(p=0.2)
        self.act = nn.SELU(inplace=False)
        self.temp = temperature

    @staticmethod
    def _pairwise_mul_nodes(x: torch.Tensor) -> torch.Tensor:
        nb_nodes = x.size(1)
        x_exp = x.unsqueeze(2).expand(-1, -1, nb_nodes, -1)
        return x_exp * x_exp.transpose(1, 2)

    def _derive_att_map_master(self, x: torch.Tensor, master: torch.Tensor) -> torch.Tensor:
        att_map = torch.tanh(self.att_projM(x * master))
        att_map = torch.matmul(att_map, self.att_weightM) / self.temp
        return F.softmax(att_map, dim=-2)

    def _derive_att_map(self, x: torch.Tensor, num_type1: int, num_type2: int) -> torch.Tensor:
        att_map = torch.tanh(self.att_proj(self._pairwise_mul_nodes(x)))
        att_board = torch.zeros_like(att_map[:, :, :, 0]).unsqueeze(-1)
        att_board[:, :num_type1, :num_type1, :] = torch.matmul(
            att_map[:, :num_type1, :num_type1, :], self.att_weight11
        )
        att_board[:, num_type1:, num_type1:, :] = torch.matmul(
            att_map[:, num_type1:, num_type1:, :], self.att_weight22
        )
        att_board[:, :num_type1, num_type1:, :] = torch.matmul(
            att_map[:, :num_type1, num_type1:, :], self.att_weight12
        )
        att_board[:, num_type1:, :num_type1, :] = torch.matmul(
            att_map[:, num_type1:, :num_type1, :], self.att_weight12
        )
        return F.softmax(att_board / self.temp, dim=-2)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor, master: Optional[torch.Tensor] = None):
        num_type1 = x1.size(1)
        num_type2 = x2.size(1)
        x = torch.cat([self.proj_type1(x1), self.proj_type2(x2)], dim=1)
        if master is None:
            master = torch.mean(x, dim=1, keepdim=True)
        x = self.input_drop(x)
        att_map = self._derive_att_map(x, num_type1, num_type2)

        att_m = self._derive_att_map_master(x, master)
        master = self.proj_with_attM(torch.matmul(att_m.squeeze(-1).unsqueeze(1), x)) + self.proj_without_attM(master)

        x = self.proj_with_att(torch.matmul(att_map.squeeze(-1), x)) + self.proj_without_att(x)
        org_size = x.size()
        x = self.bn(x.view(-1, org_size[-1])).view(org_size)
        return x.narrow(1, 0, num_type1), x.narrow(1, num_type1, num_type2), master


class _GraphPool(nn.Module):
    def __init__(self, k: float, in_dim: int, p: float) -> None:
        super().__init__()
        self.k = k
        self.sigmoid = nn.Sigmoid()
        self.proj = KANLinear(in_dim, 1)
        self.drop = nn.Dropout(p=p) if p > 0 else nn.Identity()

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        scores = self.sigmoid(self.proj(self.drop(h)))
        _, n_nodes, n_feat = h.size()
        n_keep = max(int(n_nodes * self.k), 1)
        _, idx = torch.topk(scores, n_keep, dim=1)
        idx = idx.expand(-1, -1, n_feat)
        return torch.gather(h * scores, 1, idx)


class _GraphAttentionLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, temperature: float = 1.0) -> None:
        super().__init__()
        self.att_proj = KANLinear(in_dim, out_dim)
        self.proj_with_att = KANLinear(in_dim, out_dim)
        self.proj_without_att = KANLinear(in_dim, out_dim)
        self.att_weight = nn.Parameter(torch.empty(out_dim, 1))
        self.bn = nn.BatchNorm1d(out_dim)
        self.input_drop = nn.Dropout(p=0.2)
        self.act = nn.SELU(inplace=False)
        self.temp = temperature

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_drop(x)
        nb_nodes = x.size(1)
        x_exp = x.unsqueeze(2).expand(-1, -1, nb_nodes, -1)
        att_map = torch.tanh(self.att_proj(x_exp * x_exp.transpose(1, 2)))
        att_map = F.softmax(torch.matmul(att_map, self.att_weight) / self.temp, dim=-2)
        x = self.proj_with_att(torch.matmul(att_map.squeeze(-1), x)) + self.proj_without_att(x)
        org_size = x.size()
        x = self.bn(x.view(-1, org_size[-1])).view(org_size)
        return self.act(x)


class _ResidualBlock(nn.Module):
    def __init__(self, nb_filts: List[int], first: bool = False) -> None:
        super().__init__()
        self.first = first
        if not self.first:
            self.bn1 = nn.BatchNorm2d(num_features=nb_filts[0])
        self.conv1 = nn.Conv2d(nb_filts[0], nb_filts[1], kernel_size=(2, 3), padding=(1, 1), stride=1)
        self.selu = nn.SELU(inplace=False)
        self.bn2 = nn.BatchNorm2d(num_features=nb_filts[1])
        self.conv2 = nn.Conv2d(nb_filts[1], nb_filts[1], kernel_size=(2, 3), padding=(0, 1), stride=1)
        self.downsample = nb_filts[0] != nb_filts[1]
        if self.downsample:
            self.conv_downsample = nn.Conv2d(nb_filts[0], nb_filts[1], padding=(0, 1), kernel_size=(1, 3), stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = x if self.first else self.selu(self.bn1(x))
        out = self.conv1(out)
        out = self.conv2(self.selu(self.bn2(out)))
        if self.downsample:
            identity = self.conv_downsample(identity)
        return out + identity


class _SpectroTemporalEncoder(nn.Module):
    def __init__(self, filts: List[Any]) -> None:
        super().__init__()
        self.first_bn = nn.BatchNorm2d(num_features=1)
        self.first_bn1 = nn.BatchNorm2d(num_features=64)
        self.selu = nn.SELU(inplace=False)
        self.enc = nn.Sequential(
            nn.Sequential(_ResidualBlock(nb_filts=filts[1], first=True)),
            nn.Sequential(_ResidualBlock(nb_filts=filts[2])),
            nn.Sequential(_ResidualBlock(nb_filts=filts[3])),
            nn.Sequential(_ResidualBlock(nb_filts=filts[4])),
            nn.Sequential(_ResidualBlock(nb_filts=filts[4])),
            nn.Sequential(_ResidualBlock(nb_filts=filts[4])),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2).unsqueeze(dim=1)
        x = F.max_pool2d(torch.abs(x), (3, 3))
        x = self.selu(self.first_bn(x))
        x = self.enc(x)
        return self.selu(self.first_bn1(x))


class _HSGALBranch(nn.Module):
    def __init__(self, gat_dims: List[int], temperatures: List[float], pool_ratios: List[float]) -> None:
        super().__init__()
        self.master = nn.Parameter(torch.empty(1, 1, gat_dims[0]))
        self.HtrgGAT_layer_ST1 = _HtrgGraphAttentionLayer(gat_dims[0], gat_dims[1], temperature=temperatures[2])
        self.HtrgGAT_layer_ST2 = _HtrgGraphAttentionLayer(gat_dims[1], gat_dims[1], temperature=temperatures[2])
        self.pool_hS = _GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        self.pool_hT = _GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        self.drop_way = nn.Dropout(0.2, inplace=False)

    def forward(self, out_t: torch.Tensor, out_s: torch.Tensor):
        out_T, out_S, master = self.HtrgGAT_layer_ST1(out_t, out_s, master=self.master)
        out_S = self.pool_hS(out_S)
        out_T = self.pool_hT(out_T)
        out_T_aug, out_S_aug, master_aug = self.HtrgGAT_layer_ST2(out_T, out_S, master=master)
        return (
            self.drop_way(out_T + out_T_aug),
            self.drop_way(out_S + out_S_aug),
            self.drop_way(master + master_aug),
        )


class _KANAASISTBackend(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        filts: List[Any] = [128, [1, 32], [32, 32], [32, 64], [64, 64]]
        gat_dims = [64, 32]
        pool_ratios = [0.5, 0.5, 0.5, 0.5]
        temperatures = [2.0, 2.0, 100.0, 100.0]

        self.drop = nn.Dropout(0.5, inplace=False)
        self.drop_way = nn.Dropout(0.2, inplace=False)
        self.attention = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=(1, 1)),
            nn.SELU(inplace=False),
            nn.BatchNorm2d(128),
            nn.Conv2d(128, 64, kernel_size=(1, 1)),
        )
        self.pos_S = nn.Parameter(torch.empty(1, filts[0] // 3, filts[-1][-1]))
        self.pos_T = nn.Parameter(torch.empty(1, 400, filts[0]))

        self.GAT_layer_S = _GraphAttentionLayer(filts[-1][-1], gat_dims[0], temperature=temperatures[0])
        self.GAT_layer_T = _GraphAttentionLayer(filts[-1][-1], gat_dims[0], temperature=temperatures[1])

        self.branch1 = _HSGALBranch(gat_dims, temperatures, pool_ratios)
        self.branch2 = _HSGALBranch(gat_dims, temperatures, pool_ratios)
        self.branch3 = _HSGALBranch(gat_dims, temperatures, pool_ratios)
        self.branch4 = _HSGALBranch(gat_dims, temperatures, pool_ratios)

        self.pool_S = _GraphPool(pool_ratios[0], gat_dims[0], 0.3)
        self.pool_T = _GraphPool(pool_ratios[1], gat_dims[0], 0.3)
        self.out_layer = KANLinear(5 * gat_dims[1], 2)
        self.enc = _SpectroTemporalEncoder(filts=filts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pos_T[:, : x.size(1), :]
        x = self.enc(x)
        w = self.attention(x)

        m = torch.sum(x * F.softmax(w, dim=-1), dim=-1)
        e_S = m.transpose(1, 2) + self.pos_S
        out_S = self.pool_S(self.GAT_layer_S(e_S))

        m1 = torch.sum(x * F.softmax(w, dim=-2), dim=-2)
        out_T = self.pool_T(self.GAT_layer_T(m1.transpose(1, 2)))

        out_T1, out_S1, master1 = self.branch1(out_T, out_S)
        out_T2, out_S2, master2 = self.branch2(out_T, out_S)
        out_T3, out_S3, master3 = self.branch3(out_T, out_S)
        out_T4, out_S4, master4 = self.branch4(out_T, out_S)

        out_T = torch.amax(torch.stack([out_T1, out_T2, out_T3, out_T4]), dim=0)
        out_S = torch.amax(torch.stack([out_S1, out_S2, out_S3, out_S4]), dim=0)
        master = torch.amax(torch.stack([master1, master2, master3, master4]), dim=0)

        T_max, _ = torch.max(torch.abs(out_T), dim=1)
        T_avg = torch.mean(out_T, dim=1)
        S_max, _ = torch.max(torch.abs(out_S), dim=1)
        S_avg = torch.mean(out_S, dim=1)

        last_hidden = torch.cat([T_max, T_avg, S_max, S_avg, master.squeeze(1)], dim=1)
        return self.out_layer(self.drop(last_hidden))


class SpectraAASIST3Model(nn.Module):
    """
    Wav2Vec 2.0 XLS-R-300M + Spectra-AASIST3 Graph-Attention Speech Anti-Spoofing Network.
    - Expects 16 kHz pre-emphasized (coeff=0.97) waveform tensor of shape [B, 64600].
    - Outputs [B, 2] logits where index 0 = SPOOF / FAKE and index 1 = BONA-FIDE / REAL.
    """

    WINDOW_SAMPLES: int = 64600
    PREEMPH_COEFF: float = 0.97

    def __init__(self) -> None:
        super().__init__()
        self.ssl_encoder = _Wav2Vec2XLSRFrontend(normalize_waveform=False)
        self.bridge = _MLPBridge(1024, 128, hidden_dim=128, dropout=0.1, n_layers=1)
        self.aasist = _KANAASISTBackend()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ssl_encoder(x)
        x = self.bridge(x)
        return self.aasist(x)
