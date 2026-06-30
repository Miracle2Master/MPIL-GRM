from models.kan import KANBlockGC
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

from models.kan_fusion import KANFusion


class SSD_SSM(nn.Module):
    """
    State Space Duality SSM (GRN version)
    A_g is scalar, B_g is vector
    """

    def __init__(self, d_model):
        super().__init__()

        # A_g : scalar
        self.A_proj = nn.Linear(d_model, 1)
        self.conv = nn.Conv1d(in_channels=d_model, out_channels=d_model, kernel_size=3, padding=1)
        self.activate = nn.GELU()
        # B_g : vector
        self.B_proj = nn.Linear(d_model, d_model)

        # output projection
        self.C = nn.Linear(d_model, d_model)

    def forward(self, x, reverse=False):
        """
        x: [G, d_model]   (gene-wise)
        """
        # print("x:", x.shape)
        G, d = x.shape
        device = x.device
        x_conv = self.conv(x.unsqueeze(0).transpose(1, 2)).squeeze(0).transpose(0, 1)
        x_conv = self.activate(x_conv)
        s = torch.zeros(d, device=device)
        outputs = []

        indices = range(G - 1, -1, -1) if reverse else range(G)

        for g in indices:
            x_g = x_conv[g]

            # ---- SSD parameters ----
            A_g = torch.sigmoid(self.A_proj(x_g))      # scalar in (0,1)
            B_g = self.B_proj(x_g)                     # [d_model]

            # ---- state update ----
            s = A_g * s + B_g * x_g

            y_g = self.C(s)
            outputs.append(y_g)

        if reverse:
            outputs = outputs[::-1]

        return torch.stack(outputs, dim=0)

class BiMambaBlock(nn.Module):
    def __init__(self, in_feature, d_model):
        super().__init__()

        self.liner = nn.Linear(in_feature, d_model)
        # self.kan_block = KANBlockGC(
        #     in_dim=in_feature,
        #     out_dim=d_model,
        #     hidden_dim=d_model*2,
        #     kernel_size=3,
        #     dropout=0.1
        # )
        self.res = nn.Linear(in_feature, d_model)

        self.norm = nn.LayerNorm(d_model)


        self.ssm = SSD_SSM(d_model)

        self.out_proj = nn.Linear(d_model, in_feature)

    def forward(self, x):
        """
        x: [G, in_feature]
        """
        residual = self.res(x)

        x = self.liner(x)
        x = self.norm(x)

        # ===== Bi-directional Mamba =====
        y_fwd = self.ssm(x, reverse=False)
        y_bwd = self.ssm(x, reverse=True)

        x = y_fwd + y_bwd     # merge (most stable)

        x = x + residual
        x = self.out_proj(x)
        # Missing normalization layer here
        return x


class BiMAMChannel(nn.Module):
    """
    Shared Bi-Mamba Channel with weighted fusion
    """

    def __init__(
        self,
        in_feature,
        final_dim,
        d_model=64,
        depth=2
    ):
        super().__init__()

        # ---- shared BiMamba blocks ----
        self.blocks = nn.ModuleList(
            [BiMambaBlock(in_feature=in_feature, d_model=d_model) for _ in range(depth)]
        )

        # ---- learnable fusion weights ----
        self.fusion_logits = nn.Parameter(torch.zeros(3))

        # ---- output projection ----
        self.resultffn = nn.Linear(in_feature, final_dim)
        self.norm_out = nn.LayerNorm(final_dim)

    def forward(self, x, edge_index=None):
        """
        x1, x2, x3: [G, in_feature]
        """

        def run_mamba(x):
            h = x
            for blk in self.blocks:
                h = blk(h)
            return h

        # ---- shared Mamba encoding ----
        h = run_mamba(x)
        h = self.resultffn(h)
        return self.norm_out(h)   # [G, final_dim]