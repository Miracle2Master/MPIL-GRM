"""
TriPathGRN — Three-Pathway Graph Contrastive Learning GRN Model
===============================================================
GCN + RGAT + Mamba triple-encoder architecture, with cross-view contrastive loss
(NT-Xent / InfoNCE) between node embeddings.

References:
  - GP-DHT (2026): Dual-Head Transformer with Contrastive Learning for GRN
  - Supervised Graph Contrastive Learning for GRNs (Oshima et al., 2025)
  - SimCLR (Chen et al., 2020): A Simple Framework for Contrastive Learning

Contrastive strategy:
  Positive pairs: same gene across different encoder views (Z_pe ↔ Z_gat, Z_gat ↔ Z_mamba, Z_pe ↔ Z_mamba)
  Negative pairs: different genes across views (in-batch negative sampling)
"""

from models.conv import PriorGraphEmbeddingModel  # Original Node2Vec
from models.rgat import RGAT
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.mamba import BiMAMChannel
from torch.nn import Linear
from torch_geometric.utils import dense_to_sparse
from models.layers import GATv2Conv_Decoder, GATv2Conv_Encoder, GATv2Conv_Encoder2, GATv2Conv_Decoder2, GCN2GATv2Conv_Decoder, GCN2GATv2Conv_Encoder, GINConv_Decoder, GINConv_Encoder,SAGEConv_Encoder, SAGEConv_Decoder,  GCNBlocksTransformer_Encoder,GCNTransformerConv_Decoder,GCN2Conv_Encoder, GCN2Conv_Decoder

class ConstrainedGRN_Contrastive(nn.Module):
    """
    ConstrainedGRN with cross-view contrastive learning on node embeddings.

    Additional parameters:
        temperature (float): NT-Xent temperature coefficient, default 0.07
        lambda_contrast (float): Contrastive loss weight, default 0.1
        proj_dim (int): Contrastive projection head output dimension, default 16
    """

    def __init__(self,
                 gene_nums,
                 in_feature,
                 d_model=32,
                 hidden_dim=64,
                 dropout=0.2,
                 gcn_layers=2,
                 n=5,
                 device='cpu',
                 temperature=0.07,
                 lambda_contrast=0.1,
                 proj_dim=16):
        super().__init__()

        self.temperature = temperature
        self.lambda_contrast = lambda_contrast
        self.d_model = d_model

        # ========================
        # Three encoders (same as original model)
        # ========================

        # Mamba encoder
        self.encoder = BiMAMChannel(in_feature, d_model)

        # GCN encoder (with prior graph embedding pretraining)
        self.pe = PriorGraphEmbeddingModel(
            gene_nums, gcn_hidden_dim=hidden_dim, out_dim=d_model,
            gcn_layers=gcn_layers, dropout=dropout)  # Original Node2Vec


        # RGAT encoder (2 views: smoothed + discretized)
        self.gat = RGAT(
            feature_dim=in_feature,
            hidden_dim=hidden_dim,
            out_dim=d_model,
            data_num=2,
            Conv_Encoder=GATv2Conv_Encoder2,
            Conv_Decoder=GATv2Conv_Decoder2,
            device=device)

        # ========================
        # Contrastive learning projection head
        # Projects d_model-dim embeddings to proj_dim space for contrast
        # Following SimCLR: 2-layer MLP + ReLU + BN
        # ========================
        self.contrast_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.BatchNorm1d(d_model),
            nn.ReLU(),
            nn.Linear(d_model, proj_dim),
        )

        # ========================
        # Edge encoding and fusion (same as original model)
        # ========================
        self.att_mlp = nn.ModuleList([
            Linear(d_model, 16) for _ in range(n)
        ])

        self.res_liner = nn.ModuleList([
            Linear(d_model, 1) for _ in range(n)
        ])

        self.query = Linear(16, 1)

        self.edge_emb_encoder_list = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model * 3, d_model),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(d_model, d_model)
            ) for _ in range(n)
        ])

        self.fuse_mlp = nn.Sequential(
            nn.Linear(d_model * 3, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def pre(self, adj):
        """Node2Vec pretraining (same as original model)"""
        self.pe.pretrain_node2vec(adj)

    # ----------------------------------------------------------------
    # Contrastive loss: NT-Xent (Normalized Temperature-scaled Cross Entropy)
    # ----------------------------------------------------------------
    def _nt_xent_loss(self, z1, z2):
        """
        Compute NT-Xent contrastive loss between two view node embeddings.

        Args:
            z1, z2: [N, proj_dim]  L2-normalized projected embeddings
        Returns:
            scalar loss
        """
        N = z1.size(0)
        # Concatenate to form [2N, proj_dim]
        z = torch.cat([z1, z2], dim=0)  # [2N, D]

        # Cosine similarity matrix [2N, 2N]
        sim = torch.mm(z, z.t()) / self.temperature

        # Positive pairs: z1[i] ↔ z2[i] are mutual positives
        # For the first N samples (from z1), positives are in [N, 2N) (i.e., z2)
        # For the last N samples (from z2), positives are in [0, N) (i.e., z1)
        pos_sim = torch.cat([
            torch.diag(sim, diagonal=N)[:N],   # z1[i] vs z2[i]
            torch.diag(sim, diagonal=-N)[:N],  # z2[i] vs z1[i]
        ], dim=0)  # [2N]

        # Negative mask: exclude self
        mask = torch.eye(2 * N, device=z.device, dtype=torch.bool)
        # Also exclude positive positions
        mask[N:, :N] = torch.eye(N, device=z.device, dtype=torch.bool)
        mask[:N, N:] = torch.eye(N, device=z.device, dtype=torch.bool)

        sim = sim.masked_fill(mask, float('-inf'))

        # Numerator: exp(pos_sim), denominator: sum(exp(all except self & positive))
        numerator = torch.exp(pos_sim)
        denominator = torch.exp(sim).sum(dim=1)

        loss = -torch.log(numerator / denominator).mean()
        return loss

    def compute_contrastive_loss(self, pe_emb, gat_emb, z_mamba):
        """
        Compute contrastive loss across three views.

        Computes NT-Xent loss for three pairs of views and averages:
          L_contrast = (L(pe, gat) + L(gat, mamba) + L(pe, mamba)) / 3

        Args:
            pe_emb:   [N, d_model]  GCN encoder output
            gat_emb:  [N, d_model]  RGAT encoder output
            z_mamba:  [N, d_model]  Mamba encoder output
        Returns:
            scalar contrastive loss
        """
        # Project to contrastive space via projection head and L2-normalize
        z_pe = F.normalize(self.contrast_proj(pe_emb), dim=1)
        z_gat = F.normalize(self.contrast_proj(gat_emb), dim=1)
        z_mb = F.normalize(self.contrast_proj(z_mamba), dim=1)

        # Contrastive loss on three pairs of views
        loss_pe_gat = self._nt_xent_loss(z_pe, z_gat)
        loss_gat_mb = self._nt_xent_loss(z_gat, z_mb)
        loss_pe_mb = self._nt_xent_loss(z_pe, z_mb)

        contrast_loss = (loss_pe_gat+loss_gat_mb + loss_pe_mb) / 3.0
        return contrast_loss

    # ----------------------------------------------------------------
    # Forward pass (same as original model, additionally returns contrastive loss)
    # ----------------------------------------------------------------
    def forward(self,x_std, x_smo, x_dis, adj, edge_index=None,
                return_contrast_loss=False):
        """
        Forward pass.

        Args:
            x_std, x_smo, x_dis: three expression feature matrices
            adj: adjacency matrix
            edge_index: edge index [2, E]
            return_contrast_loss: whether to return contrastive loss (True during training)
        Returns:
            If return_contrast_loss=False: (output_list, x_reco)
            If return_contrast_loss=True:  (output_list, x_reco, contrast_loss)
        """
        # ---- Mamba encoder ----
        z_mamba = self.encoder(x_std)

        # ---- GCN encoder ----
        pe_emb = self.pe(adj)

        # ---- RGAT encoder ----
        adj_sprese, _ = dense_to_sparse(adj)
        gat_emb, x_reco = self.gat([ x_smo, x_dis], [ adj_sprese, adj_sprese])

        # ---- Contrastive loss (during training) ----
        contrast_loss = None
        if return_contrast_loss:
            contrast_loss = self.compute_contrastive_loss(pe_emb, gat_emb, z_mamba)

        # ---- Node embeddings from three views ----
        emb_list = [pe_emb, gat_emb, z_mamba]

        # ---- Edge encoding & attention fusion ----
        tf_idx = edge_index[:, 0]
        target_idx = edge_index[:, 1]

        edge_emb_list = []
        att_list = []
        div = 0
        alpha_list = []

        for i in range(len(emb_list)):
            tf_emb = emb_list[i][tf_idx]
            target_emb = emb_list[i][target_idx]
            edge_emb_list.append(
                self.edge_emb_encoder_list[i](
                    torch.cat([tf_emb, target_emb, tf_emb * target_emb], dim=-1)
                )
            )
            att_list.append(
                self.query(F.tanh(self.att_mlp[i](edge_emb_list[i])))
            )
            div += torch.exp(att_list[-1])

        for att in att_list:
            alpha_list.append(torch.exp(att) / div)

        x = torch.cat(
            [alpha_list[i] * edge_emb_list[i] for i in range(len(edge_emb_list))],
            dim=-1
        )

        output_list = []
        for i in range(len(edge_emb_list)):
            output_list.append(self.res_liner[i](edge_emb_list[i]))

        output_end = self.fuse_mlp(x)
        output_list.append(output_end)

        if return_contrast_loss:
            return output_list, x_reco, contrast_loss
        else:
            return output_list, x_reco
