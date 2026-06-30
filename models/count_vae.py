import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# =========================
# Dataset
# =========================
class GeneExpressionDataset(Dataset):
    """
    Input matrix: [num_genes, num_cells]
    Each row is a gene's expression across all cells
    """
    def __init__(self, x):
        if not torch.is_tensor(x):
            x = torch.tensor(x, dtype=torch.float32)
        self.x = x.float()

    def __len__(self):
        return self.x.size(0)

    def __getitem__(self, idx):
        return self.x[idx]


# =========================
# NB / ZINB loss
# =========================
def log_nb_positive(x, mu, theta, eps=1e-8):
    """
    NB log-likelihood
    x, mu, theta: same shape
    x >= 0
    """
    if theta.ndimension() == 1:
        theta = theta.view(1, -1)

    log_theta_mu_eps = torch.log(theta + mu + eps)

    res = (
        theta * (torch.log(theta + eps) - log_theta_mu_eps)
        + x * (torch.log(mu + eps) - log_theta_mu_eps)
        + torch.lgamma(x + theta)
        - torch.lgamma(theta)
        - torch.lgamma(x + 1.0)
    )
    return res


def log_zinb_positive(x, mu, theta, pi, eps=1e-8):
    """
    ZINB log-likelihood
    pi: dropout logits or probs? Here using probs in (0,1)
    """
    if theta.ndimension() == 1:
        theta = theta.view(1, -1)

    nb_case = log_nb_positive(x, mu, theta, eps=eps)
    pi = torch.clamp(pi, eps, 1.0 - eps)

    zero_nb = torch.pow(theta / (theta + mu + eps), theta)
    zero_case = torch.log(pi + (1.0 - pi) * zero_nb + eps)
    non_zero_case = torch.log(1.0 - pi + eps) + nb_case

    res = torch.where(x < eps, zero_case, non_zero_case)
    return res


def kl_normal(mu, logvar):
    return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())


# =========================
# NB-VAE / ZINB-VAE
# =========================
class CountVAE(nn.Module):
    """
    Input:  [batch_size, num_cells]   (one gene per row)
    Output:
        z:        [batch_size, latent_dim]
        mean:     [batch_size, num_cells]
        theta:    [batch_size, num_cells] or broadcastable
        pi:       [batch_size, num_cells]  (only ZINB)
    """
    def __init__(
        self,
        input_dim,
        hidden_dims,
        latent_dim=64,
        dropout=0.1,
        likelihood="nb",   # "nb" or "zinb"
    ):
        super().__init__()
        assert likelihood in {"nb", "zinb"}
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.likelihood = likelihood

        h1, h2 = hidden_dims

        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(h2, latent_dim)
        self.fc_logvar = nn.Linear(h2, latent_dim)

        # Decoder backbone
        self.decoder_backbone = nn.Sequential(
            nn.Linear(latent_dim, h2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h2, h1),
            nn.ReLU(),
        )

        # mean > 0
        self.decoder_mean = nn.Linear(h1, input_dim)

        # dispersion > 0
        self.decoder_theta = nn.Linear(h1, input_dim)

        # dropout prob in (0,1), only for ZINB
        if self.likelihood == "zinb":
            self.decoder_pi = nn.Linear(h1, input_dim)

    def encode(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    @staticmethod
    def reparameterize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = self.decoder_backbone(z)

        # softplus ensures positive values
        mean = F.softplus(self.decoder_mean(h)) + 1e-4
        theta = F.softplus(self.decoder_theta(h)) + 1e-4

        out = {
            "mean": mean,
            "theta": theta,
        }

        if self.likelihood == "zinb":
            pi = torch.sigmoid(self.decoder_pi(h))
            out["pi"] = pi

        return out

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        dec = self.decode(z)

        return {
            "mu": mu,
            "logvar": logvar,
            "z": z,
            **dec
        }


# =========================
# Loss
# =========================
def count_vae_loss(outputs, x, beta=1.0, likelihood="nb"):
    mu_z = outputs["mu"]
    logvar = outputs["logvar"]
    mean = outputs["mean"]
    theta = outputs["theta"]

    if likelihood == "nb":
        recon_log_prob = log_nb_positive(x, mean, theta)
    elif likelihood == "zinb":
        pi = outputs["pi"]
        recon_log_prob = log_zinb_positive(x, mean, theta, pi)
    else:
        raise ValueError(f"Unsupported likelihood: {likelihood}")

    recon_loss = -torch.mean(recon_log_prob)
    kl_loss = kl_normal(mu_z, logvar)
    total_loss = recon_loss + beta * kl_loss

    return total_loss, recon_loss, kl_loss


# =========================
# Train
# =========================
def train_count_vae(
    model,
    x,
    epochs=100,
    batch_size=64,
    lr=1e-3,
    beta=1.0,
    device="cuda",
):
    dataset = GeneExpressionDataset(x)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        total_recon = 0.0
        total_kl = 0.0

        for batch_x in loader:
            batch_x = batch_x.to(device)

            optimizer.zero_grad()
            outputs = model(batch_x)
            loss, recon_loss, kl_loss = count_vae_loss(
                outputs, batch_x, beta=beta, likelihood=model.likelihood
            )
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_recon += recon_loss.item()
            total_kl += kl_loss.item()

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"[{model.likelihood.upper()}-VAE] Epoch {epoch:03d} | "
                f"Loss: {total_loss / len(loader):.4f} | "
                f"Recon: {total_recon / len(loader):.4f} | "
                f"KL: {total_kl / len(loader):.4f}"
            )

    return model


# =========================
# Extract latent / reconstruction
# =========================
@torch.no_grad()
def reconstruct_and_get_latent(model, x, device="cuda", use_mean=True, sample_recon=False):
    """
    x: [num_genes, num_cells]
    return:
        recon_mean: [num_genes, num_cells]
        z:          [num_genes, latent_dim]
        mu:         [num_genes, latent_dim]
        logvar:     [num_genes, latent_dim]
        extra:      dict(theta, pi?)
    """
    if not torch.is_tensor(x):
        x = torch.tensor(x, dtype=torch.float32)

    x = x.to(device)
    model = model.to(device)
    model.eval()

    mu, logvar = model.encode(x)
    z = mu if use_mean else model.reparameterize(mu, logvar)
    dec = model.decode(z)

    mean = dec["mean"]
    theta = dec["theta"]

    if sample_recon:
        nb = torch.distributions.NegativeBinomial(
            total_count=theta,
            probs=theta / (theta + mean)
        )
        recon = nb.sample()
        if "pi" in dec:
            dropout = torch.bernoulli(dec["pi"])
            recon = recon * (1.0 - dropout)
    else:
        recon = mean

    extra = {"theta": theta}
    if "pi" in dec:
        extra["pi"] = dec["pi"]

    return recon, z, mu, logvar, extra
