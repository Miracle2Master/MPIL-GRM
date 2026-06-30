import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import Node2Vec, GCNConv
from torch_geometric.utils import dense_to_sparse


class PriorGraphEmbeddingModel(nn.Module):
    def __init__(
        self,
        num_nodes,                          # Number of nodes in the prior graph
        n2v_dim=64,                         # Node2Vec embedding dimension
        gcn_hidden_dim=64,                  # GCN hidden layer dimension
        out_dim=64,                         # Final output dimension of the model
        gcn_layers=2,                       # Number of GCN layers (with residual connections)
        dropout=0.2,                        # Dropout rate, to prevent overfitting
        walk_length=20,                     # Node2Vec random walk length
        context_size=10,                    # Node2Vec skip-gram context window size
        walks_per_node=10,                  # Number of random walks per node
        num_negative_samples=1,             # Node2Vec negative sampling count
        p=1.0,                              # Node2Vec return parameter (controls probability of revisiting visited nodes)
        q=1.0,                              # Node2Vec in-out parameter (controls BFS vs DFS exploration bias)
        freeze_n2v=True                     # Whether to freeze Node2Vec embedding weights after pretraining
    ):
        super().__init__()

        self.num_nodes = num_nodes
        self.n2v_dim = n2v_dim
        self.dropout = dropout
        self.freeze_n2v = freeze_n2v
        self.gcn_layers = gcn_layers

        self.node2vec = None

        self.walk_length = walk_length
        self.context_size = context_size
        self.walks_per_node = walks_per_node
        self.num_negative_samples = num_negative_samples
        self.p = p
        self.q = q

        self.register_buffer("cached_x", None)
        self.is_pretrained = False

        # ===== Build GCN block =====
        self.blocks = nn.ModuleList()

        if gcn_layers == 1:
            self.blocks.append(nn.ModuleDict({
                "conv": GCNConv(n2v_dim, out_dim),
                "res": nn.Linear(n2v_dim, out_dim),
                "dropout": nn.Dropout(p=self.dropout),
                "activation": nn.ReLU(),
            }))
        else:
            # First layer
            self.blocks.append(nn.ModuleDict({
                "conv": GCNConv(n2v_dim, gcn_hidden_dim),
                "res": nn.Linear(n2v_dim, gcn_hidden_dim),
                "dropout": nn.Dropout(p=self.dropout),
                "activation": nn.ReLU(),
            }))

            # Middle layers
            for _ in range(gcn_layers - 2):
                self.blocks.append(nn.ModuleDict({
                    "conv": GCNConv(gcn_hidden_dim, gcn_hidden_dim),
                    "res": nn.Linear(gcn_hidden_dim, gcn_hidden_dim),
                    "dropout": nn.Dropout(p=self.dropout),
                    "activation": nn.ReLU(),
                }))

            # Last layer
            self.blocks.append(nn.ModuleDict({
                "conv": GCNConv(gcn_hidden_dim, out_dim),
                "res": nn.Linear(gcn_hidden_dim, out_dim),
                "dropout": nn.Dropout(p=self.dropout),
                "activation": nn.ReLU(),
            }))

    def build_node2vec(self, adj):
        edge_index, _ = dense_to_sparse(adj)

        self.node2vec = Node2Vec(
            edge_index=edge_index,
            embedding_dim=self.n2v_dim,
            walk_length=self.walk_length,
            context_size=self.context_size,
            walks_per_node=self.walks_per_node,
            num_negative_samples=self.num_negative_samples,
            p=self.p,
            q=self.q,
            sparse=True,
            num_nodes=self.num_nodes
        ).to(adj.device)

    def pretrain_node2vec(self, adj, epochs=100, lr=0.01, batch_size=128):
        self.build_node2vec(adj)

        optimizer = torch.optim.SparseAdam(self.node2vec.parameters(), lr=lr)
        loader = self.node2vec.loader(batch_size=batch_size, shuffle=True)

        self.node2vec.train()
        for epoch in range(epochs):
            total_loss = 0.0
            for pos_rw, neg_rw in loader:
                pos_rw = pos_rw.to(adj.device)
                neg_rw = neg_rw.to(adj.device)

                optimizer.zero_grad()
                loss = self.node2vec.loss(pos_rw, neg_rw)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            if (epoch + 1) % 10 == 0:
                print(f"[Node2Vec] Epoch {epoch+1}, Loss: {total_loss / len(loader):.4f}")

        self.node2vec.eval()
        with torch.no_grad():
            x = self.node2vec()

        if self.freeze_n2v:
            x = x.detach()

        self.cached_x = x
        self.is_pretrained = True

    def forward(self, adj):
        if not self.is_pretrained:
            raise RuntimeError("Please call pretrain_node2vec() first")

        edge_index, _ = dense_to_sparse(adj)
        if adj.is_sparse:
            adj = adj.to_dense()  # Convert sparse to dense
        x = self.cached_x

        for i, block in enumerate(self.blocks):
            x = block["dropout"](x)

            conv_out = block["conv"](x, edge_index)
            res_out = block["res"](x)

            x = conv_out + res_out
            x = block["activation"](x) if i != len(self.blocks) - 1 else x

        return x

    def get_node2vec_embedding(self):
        return self.cached_x