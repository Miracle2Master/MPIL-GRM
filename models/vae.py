
import torch
import torch.nn as nn
import torch.nn.functional as F

class VAE(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim):

        super(VAE, self).__init__()

        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),  # Linear transform from input layer to hidden layer
            nn.ReLU(),  # ReLU activation
            nn.Linear(hidden_dim, latent_dim * 2)  # Output mean and variance
        )

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),  # Linear transform from latent space to hidden layer
            nn.ReLU(),  # ReLU activation
            nn.Linear(hidden_dim, input_dim),  # Linear transform from hidden layer to input space
            nn.Sigmoid()  # Output values in range [0, 1]
        )

    def reparameterize(self, mu, logvar):
        # Reparameterization trick for sampling from latent space
        std = torch.exp(0.5 * logvar)  # Compute standard deviation
        eps = torch.randn_like(std)  # Generate random noise with same shape as standard deviation
        return mu + eps * std  # Return sampled value

    def forward(self, x):
        # Forward pass
        h = self.encoder(x)  # Input data through encoder
        mu, logvar = h.chunk(2, dim=-1)  # Split encoder output into mean and variance

        z = self.reparameterize(mu, logvar)  # Sample from latent space

        reconstructed = self.decoder(z)  # Decoder generates reconstructed data
        return reconstructed, mu, logvar  # Return reconstructed data, mean, and variance


def vae_loss(reconstructed, x, mu, logvar):

    reconstruction_loss = F.mse_loss(reconstructed, x)

    kl_divergence = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

    total_loss = reconstruction_loss + kl_divergence
    return total_loss