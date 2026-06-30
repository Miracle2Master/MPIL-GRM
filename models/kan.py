import torch
import torch.nn as nn
import torch.nn.functional as F


class KANLayerGC(nn.Module):
    """
    Input:  [genes, cells]
    Output: [genes, cells]

    Approach:
    - Each gene's cell expression vector serves as a sample
    - Perform nonlinear basis function mapping
    """
    def __init__(self, in_dim, out_dim, hidden_dim=None, dropout=0.1):
        super().__init__()

        self.base_proj = nn.Linear(in_dim, hidden_dim)
        self.basis_proj = nn.Linear(in_dim * 4, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        x: [genes, cells]
        """
        b1 = x
        b2 = x * x
        b3 = torch.sin(x)
        b4 = torch.tanh(x)

        basis = torch.cat([b1, b2, b3, b4], dim=-1)   # [genes, 4*cells]
        # print(f"basis shape: {basis.shape}")
        # print(f"x shape: {x.shape}")
        # print(f"self.base_proj weight shape: {self.base_proj.weight.shape}")
        # print(f"self.basis_proj weight shape: {self.basis_proj.weight.shape}")
        h = self.base_proj(x) + self.basis_proj(basis)   # [genes, hidden]
        h = F.gelu(h)
        h = self.dropout(h)

        out = self.out_proj(h)   # [genes, cells]
        return out


class KANBlockGC(nn.Module):
    """
    Input:  [genes, cells]
    Output: [genes, cells]

    Paper logic correspondence:
    KANLayer -> depthwise conv -> LayerNorm
    """
    def __init__(self, in_dim, out_dim, hidden_dim=64, kernel_size=3, dropout=0.1):
        super().__init__()
        hidden_dim = in_dim if hidden_dim is None else hidden_dim

        self.resprjo = nn.Linear(in_dim, out_dim)
        self.kan = KANLayerGC(
            in_dim=in_dim,
            out_dim=out_dim,
            hidden_dim=hidden_dim,
            dropout=dropout
        )

        # Depthwise conv along genes dimension, modeling local gene neighborhood structure
        # Input to Conv1d is in format [B, C, L]
        # Here cells are treated as channels, genes as sequence length
        self.dwconv = nn.Conv1d(
            in_channels=out_dim,
            out_channels=out_dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=out_dim
        )

        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        x: [genes, cells]
        """
        residual = self.resprjo(x)

        x = self.kan(x)                    # [genes, cells]
        # print(f"KAN output shape: {x.shape}")

        x = x.transpose(0, 1).unsqueeze(0) # [1, cells, genes]
        # print(f"Before DWConv, shape: {x.shape}")
        x = self.dwconv(x)
        x = x.squeeze(0).transpose(0, 1)   # [genes, cells]

        x = self.dropout(x)
        x = self.norm(x + residual)

        return x