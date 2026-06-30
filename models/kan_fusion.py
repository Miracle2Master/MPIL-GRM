import torch
import torch.nn as nn
import torch.nn.functional as F
class BSpline1D(nn.Module):
    def __init__(self, xmin=-1.0, xmax=1.0, n_knots=16):
        super().__init__()
        knots = torch.linspace(xmin, xmax, n_knots)
        self.register_buffer("knots", knots)
        self.delta = knots[1] - knots[0]

    def forward(self, x):
        """
        x: (G,)
        return: (G, K)
        """
        x = x.unsqueeze(-1)              # (G, 1)
        dist = torch.abs(x - self.knots) # (G, K)
        basis = torch.clamp(1 - dist / self.delta, min=0.)
        return basis

class KAN1D(nn.Module):
    def __init__(self, d_model, n_knots=16):
        super().__init__()
        self.basis = BSpline1D(n_knots=n_knots)
        self.coeff = nn.Parameter(
            torch.randn(n_knots, d_model) * 0.1
        )

    def forward(self, x):
        """
        x: (G,)
        return: (G, d_model)
        """
        B = self.basis(x)          # (G, K)
        return B @ self.coeff      # (G, d_model)

class KANFusion(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.kan_std = KAN1D(d_model)
        self.kan_dis = KAN1D(d_model)
        self.kan_smo = KAN1D(d_model)

    def forward(self, X_std, X_dis, X_smo):
        """
        X_* : (G, C)
        return: (G, d_model)
        """
        G, C = X_std.shape
        z = 0.0

        # Aggregate along cell dimension
        for c in range(C):
            z = (
                z
                + self.kan_std(X_std[:, c])
                + self.kan_dis(X_dis[:, c])
                + self.kan_smo(X_smo[:, c])
            )

        z = z / C   # normalize
        assert z.shape == (G, self.kan_std.coeff.shape[1])
        return z
