import torch
import torch.nn as nn
import torch.nn.functional as F

def compute_mi_adj(x):
    """
    x: [G, N_cells]
    return: [G, G]
    """

    x = x - x.mean(dim=1, keepdim=True)
    cov = torch.matmul(x, x.T) / (x.shape[1] - 1)

    var = torch.diag(cov)
    std = torch.sqrt(var + 1e-6)

    corr = cov / (std.unsqueeze(1) * std.unsqueeze(0) + 1e-6)

    # MI ≈ -log(1 - corr^2)
    mi = -torch.log(1 - corr**2 + 1e-6)

    return mi

def topk_adj(adj, k=20):
    topk = torch.topk(adj, k=k, dim=-1)

    mask = torch.zeros_like(adj)
    mask.scatter_(1, topk.indices, 1.0)

    return adj * mask


def build_topk_graph(x, k=10):
    """
    Retain the k most correlated neighbors per gene
    """

    x = x - x.mean(dim=1, keepdim=True)
    x = x / (x.std(dim=1, keepdim=True) + 1e-8)

    corr = torch.matmul(x, x.T) / x.shape[1]

    G = corr.shape[0]
    adj = torch.zeros_like(corr)

    for i in range(G):
        _, idx = torch.topk(torch.abs(corr[i]), k=k+1)  # +1 to include self
        adj[i, idx[1:]] = 1  # Remove self

    return adj

def build_tf_mask(tf_list, gene_list):

    G = len(gene_list)
    mask = torch.zeros(G, G)

    tf_set = set(tf_list)

    for i, g1 in enumerate(gene_list):
        if g1 in tf_set:
            mask[i, :] = 1.0  # TF → all genes

    return mask