import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    GATConv,GATv2Conv,SAGEConv,GCNConv,GCN2Conv,RGATConv,TransformerConv,GINConv,GraphSAGE
)
from torch_geometric.utils import dense_to_sparse

class SAGEConv_Encoder(torch.nn.Module):
    """
    Encoder based on GraphSAGE convolution.

    Parameters
    ----------
    in_channels : int
        Input feature dimension.
    out_channels : int
        Output feature dimension.
    """
    def __init__(self, in_channels, out_channels):
        super(SAGEConv_Encoder, self).__init__()
        self.conv1 = SAGEConv(in_channels, out_channels, normalize=True)
        self.conv2 = SAGEConv(out_channels, out_channels, normalize=True)

    def forward(self, x, edge_index):
        """
        Forward pass of the encoder.

        Parameters
        ----------
        x : torch.Tensor
            Node feature matrix of shape [num_nodes, in_channels].
        edge_index : torch.LongTensor
            Graph connectivity in COO format with shape [2, num_edges].

        Returns
        -------
        torch.Tensor
            Encoded node features of shape [num_nodes, out_channels].
        """
        x = self.conv1(x, edge_index)
        x = self.conv2(x, edge_index)
        return x


class SAGEConv_Decoder(torch.nn.Module):
    """
    Decoder based on GraphSAGE convolution for reconstruction.
    """
    def __init__(self, in_channels, out_channels):
        super(SAGEConv_Decoder, self).__init__()
        self.conv1 = SAGEConv(in_channels, in_channels, normalize=True)
        self.conv2 = SAGEConv(in_channels, out_channels, normalize=True)

    def forward(self, x, edge_index):
        """
        Forward pass of the decoder.
        """
        x = self.conv1(x, edge_index)
        x = self.conv2(x, edge_index)
        return x


class GCNv2Conv_Encoder(torch.nn.Module):
    """
    Encoder based on GCN convolution.
    """
    def __init__(self, in_channels, out_channels):
        super(GCNv2Conv_Encoder, self).__init__()
        self.conv1 = GCNConv(in_channels, out_channels, normalize=True)
        self.conv2 = GCNConv(out_channels, out_channels, normalize=True)

    def forward(self, x, edge_index):
        """
        Forward pass of the encoder.
        """
        x = self.conv1(x, edge_index)
        x = self.conv2(x, edge_index)
        return x

class GCNv2Conv_Decoder(torch.nn.Module):
    """
    Decoder based on GCN convolution for reconstruction.
    """
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(GCNv2Conv_Decoder, self).__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels, normalize=True)
        self.conv2 = GCNConv(hidden_channels, out_channels, normalize=True)

    def forward(self, x, edge_index):
        """
        Forward pass of the decoder.
        """
        x = self.conv1(x, edge_index)
        x = self.conv2(x, edge_index)
        return x


# ========== GCN Blocks (Deep GCN with residuals, from conv4.py) ==========

class GCNBlocks_Encoder(torch.nn.Module):
    """
    Multi-layer GCN Encoder with residual connections.
    Each layer contains: GCNConv + residual connection + Dropout + ReLU.
    Derived from the blocks structure of PriorGraphEmbeddingModel (conv4.py).

    Parameters
    ----------
    in_channels : int
        Input feature dimension.
    hidden_channels : int
        Hidden layer feature dimension.
    out_channels : int
        Output feature dimension.
    num_layers : int
        Number of GCN layers (default: 2).
    dropout : float
        Dropout probability (default: 0.2).
    """
    def __init__(self, in_channels, hidden_channels, out_channels,
                 num_layers=2, dropout=0.2):
        super(GCNBlocks_Encoder, self).__init__()
        self.num_layers = num_layers
        self.dropout = dropout

        self.blocks = nn.ModuleList()

        if num_layers == 1:
            self.blocks.append(nn.ModuleDict({
                "conv": GCNConv(in_channels, out_channels),
                "res": nn.Linear(in_channels, out_channels),
                "dropout": nn.Dropout(p=dropout),
                "activation": nn.ReLU(),
            }))
        else:
            # First layer: in_channels -> hidden_channels
            self.blocks.append(nn.ModuleDict({
                "conv": GCNConv(in_channels, hidden_channels),
                "res": nn.Linear(in_channels, hidden_channels),
                "dropout": nn.Dropout(p=dropout),
                "activation": nn.ReLU(),
            }))
            # Middle layers: hidden_channels -> hidden_channels
            for _ in range(num_layers - 2):
                self.blocks.append(nn.ModuleDict({
                    "conv": GCNConv(hidden_channels, hidden_channels),
                    "res": nn.Linear(hidden_channels, hidden_channels),
                    "dropout": nn.Dropout(p=dropout),
                    "activation": nn.ReLU(),
                }))
            # Last layer: hidden_channels -> out_channels
            self.blocks.append(nn.ModuleDict({
                "conv": GCNConv(hidden_channels, out_channels),
                "res": nn.Linear(hidden_channels, out_channels),
                "dropout": nn.Dropout(p=dropout),
                "activation": nn.ReLU(),
            }))

    def forward(self, x, edge_index):
        """
        Forward pass of the encoder.

        Parameters
        ----------
        x : torch.Tensor
            Node feature matrix of shape [num_nodes, in_channels].
        edge_index : torch.LongTensor
            Graph connectivity in COO format with shape [2, num_edges].

        Returns
        -------
        torch.Tensor
            Encoded node features of shape [num_nodes, out_channels].
        """
        for i, block in enumerate(self.blocks):
            x = block["dropout"](x)
            conv_out = block["conv"](x, edge_index)
            res_out = block["res"](x)
            x = conv_out + res_out
            if i != len(self.blocks) - 1:
                x = block["activation"](x)
        return x


class GCNBlocks_Decoder(torch.nn.Module):
    """
    Multi-layer GCN Decoder with residual connections, for reconstruction.
    Same structure as GCNBlocks_Encoder.

    Parameters
    ----------
    in_channels : int
        Input feature dimension (latent representation).
    hidden_channels : int
        Hidden layer feature dimension.
    out_channels : int
        Output feature dimension (original feature size).
    num_layers : int
        Number of GCN layers (default: 2).
    dropout : float
        Dropout probability (default: 0.2).
    """
    def __init__(self, in_channels, hidden_channels, out_channels,
                 num_layers=2, dropout=0.2):
        super(GCNBlocks_Decoder, self).__init__()
        self.num_layers = num_layers
        self.dropout = dropout

        self.blocks = nn.ModuleList()

        if num_layers == 1:
            self.blocks.append(nn.ModuleDict({
                "conv": GCNConv(in_channels, out_channels),
                "res": nn.Linear(in_channels, out_channels),
                "dropout": nn.Dropout(p=dropout),
                "activation": nn.ReLU(),
            }))
        else:
            # First layer: in_channels -> hidden_channels
            self.blocks.append(nn.ModuleDict({
                "conv": GCNConv(in_channels, hidden_channels),
                "res": nn.Linear(in_channels, hidden_channels),
                "dropout": nn.Dropout(p=dropout),
                "activation": nn.ReLU(),
            }))
            # Middle layers: hidden_channels -> hidden_channels
            for _ in range(num_layers - 2):
                self.blocks.append(nn.ModuleDict({
                    "conv": GCNConv(hidden_channels, hidden_channels),
                    "res": nn.Linear(hidden_channels, hidden_channels),
                    "dropout": nn.Dropout(p=dropout),
                    "activation": nn.ReLU(),
                }))
            # Last layer: hidden_channels -> out_channels
            self.blocks.append(nn.ModuleDict({
                "conv": GCNConv(hidden_channels, out_channels),
                "res": nn.Linear(hidden_channels, out_channels),
                "dropout": nn.Dropout(p=dropout),
                "activation": nn.ReLU(),
            }))

    def forward(self, x, edge_index):
        """
        Forward pass of the decoder.

        Parameters
        ----------
        x : torch.Tensor
            Node feature matrix of shape [num_nodes, in_channels].
        edge_index : torch.LongTensor
            Graph connectivity in COO format with shape [2, num_edges].

        Returns
        -------
        torch.Tensor
            Reconstructed node features of shape [num_nodes, out_channels].
        """
        for i, block in enumerate(self.blocks):
            x = block["dropout"](x)
            conv_out = block["conv"](x, edge_index)
            res_out = block["res"](x)
            x = conv_out + res_out
            if i != len(self.blocks) - 1:
                x = block["activation"](x)
        return x


class GCN2Conv_Encoder(torch.nn.Module):
    """
    Encoder based on GCNII (GCN2Conv).
    GCN2Conv requires x (current features) and x_0 (initial residual features).
    """
    def __init__(self, in_channels, out_channels):
        super(GCN2Conv_Encoder, self).__init__()
        self.lin_x0 = nn.Linear(in_channels, out_channels)
        self.conv1 = GCN2Conv(out_channels, alpha=0.1, theta=0.5, normalize=True)
        self.conv2 = GCN2Conv(out_channels, alpha=0.1, theta=0.5, normalize=True)

    def forward(self, x, edge_index):
        """
        Forward pass of the encoder.
        """
        x_0 = self.lin_x0(x)
        x = self.conv1(x_0, x_0, edge_index)
        x = self.conv2(x, x_0, edge_index)
        return x


class GCN2Conv_Decoder(torch.nn.Module):
    """
    Decoder based on GCNII (GCN2Conv) for reconstruction.
    """
    def __init__(self, in_channels, out_channels):
        super(GCN2Conv_Decoder, self).__init__()
        self.lin_x0 = nn.Linear(in_channels, out_channels)
        self.conv1 = GCN2Conv(out_channels, alpha=0.1, theta=0.5, normalize=True)
        self.conv2 = GCN2Conv(out_channels, alpha=0.1, theta=0.5, normalize=True)

    def forward(self, x, edge_index):
        """
        Forward pass of the decoder.
        """
        x_0 = self.lin_x0(x)
        x = self.conv1(x_0, x_0, edge_index)
        x = self.conv2(x, x_0, edge_index)
        return x

# GAT Encoder
class GATv2Conv_Encoder2(torch.nn.Module):
    """
    Encoder based on Graph Attention Networks (GAT).
    """
    def __init__(self, in_channels, out_channels):
        super(GATv2Conv_Encoder2, self).__init__()
        # self.conv1 = GATv2Conv(in_channels, out_channels, heads=2, concat=False)
        # self.conv2 = GATv2Conv(out_channels, out_channels, heads=2, concat=False)
        hiddem_dim = out_channels * 2  # Assuming we use 2 heads
        # print(f"hidden_dim in GATConv_Encoder: {hiddem_dim}")
        self.conv1 = GATv2Conv(
            in_channels=in_channels,
            out_channels=hiddem_dim,
            heads=2,
            dropout=0.2,
            concat=False
        )
        self.conv2 = GATv2Conv(
            in_channels=hiddem_dim,
            out_channels=out_channels,
            heads=2,
            dropout=0.2,
            concat=False
        )

    def forward(self, x, edge_index):
        """
        Forward pass of the encoder.
        """
        x = self.conv1(x, edge_index)
        # print(f"Shape after conv1 in GATConv_Encoder: {x.shape}")
        x = self.conv2(x, edge_index)
        # print(f"Shape after conv2 in GATConv_Encoder: {x.shape}")
        return x


# GAT Decoder
class GATv2Conv_Decoder2(torch.nn.Module):
    """
    Decoder based on GAT convolution for reconstruction.
    """
    def __init__(self, in_channels, out_channels):
        super(GATv2Conv_Decoder2, self).__init__()
        hiddem_dim = out_channels * 2  # Assuming we use 2 heads
        self.conv1 = GATv2Conv(
            in_channels=in_channels,
            out_channels=hiddem_dim,
            heads=2,
            dropout=0.2,
            concat=False
        )
        self.conv2 = GATv2Conv(
            in_channels=hiddem_dim,
            out_channels=out_channels ,
            heads=2,
            dropout=0.2,
            concat=False
        )

    def forward(self, x, edge_index):
        """
        Forward pass of the decoder.
        """
        x = self.conv1(x, edge_index)
        # print(f"Shape after conv1 in GATConv_Decoder: {x.shape}")
        x = self.conv2(x, edge_index)
        # print(f"Shape after conv2 in GATConv_Decoder: {x.shape}")
        return x

# GAT Encoder
class GATv2Conv_Encoder(torch.nn.Module):
    """
    Encoder based on Graph Attention Networks (GAT).
    """
    def __init__(self, in_channels, out_channels):
        super(GATv2Conv_Encoder, self).__init__()
        self.conv1 = GATv2Conv(in_channels, out_channels, heads=2, concat=False)
        self.conv2 = GATv2Conv(out_channels, out_channels, heads=2, concat=False)

    def forward(self, x, edge_index):
        """
        Forward pass of the encoder.
        """
        x = self.conv1(x, edge_index)
        x = self.conv2(x, edge_index)
        return x


# GAT Decoder
class GATv2Conv_Decoder(torch.nn.Module):
    """
    Decoder based on GAT convolution for reconstruction.
    """
    def __init__(self, in_channels, out_channels):
        super(GATv2Conv_Decoder, self).__init__()
        self.conv1 = GATv2Conv(in_channels, in_channels, heads=2, concat=False)
        self.conv2 = GATv2Conv(in_channels, out_channels, heads=2, concat=False)

    def forward(self, x, edge_index):
        """
        Forward pass of the decoder.
        """
        x = self.conv1(x, edge_index)
        x = self.conv2(x, edge_index)
        return x

# GCN + TransformerConv Encoder
class GCNTransformerConv_Encoder(torch.nn.Module):
    """
    Encoder combining GCN and TransformerConv.
    GCN captures local neighborhood structure,
    TransformerConv captures global attention-based interactions.

    Parameters
    ----------
    in_channels : int
        Input feature dimension.
    out_channels : int
        Output feature dimension.
    """
    def __init__(self, in_channels, out_channels):
        super(GCNTransformerConv_Encoder, self).__init__()
        self.gcn = GCNConv(in_channels, out_channels, normalize=True)
        self.transformer = TransformerConv(
            in_channels=out_channels,
            out_channels=out_channels,
            heads=2,
            concat=False,
            dropout=0.2
        )

    def forward(self, x, edge_index):
        """
        Forward pass of the encoder.

        Parameters
        ----------
        x : torch.Tensor
            Node feature matrix of shape [num_nodes, in_channels].
        edge_index : torch.LongTensor
            Graph connectivity in COO format with shape [2, num_edges].

        Returns
        -------
        torch.Tensor
            Encoded node features of shape [num_nodes, out_channels].
        """
        x = self.gcn(x, edge_index)
        x = self.transformer(x, edge_index)
        return x


# GCN + TransformerConv Decoder
class GCNTransformerConv_Decoder(torch.nn.Module):
    """
    Decoder combining GCN and TransformerConv for reconstruction.

    Parameters
    ----------
    in_channels : int
        Input feature dimension (latent representation).
    out_channels : int
        Output feature dimension (original feature size).
    """
    def __init__(self, in_channels, out_channels):
        super(GCNTransformerConv_Decoder, self).__init__()
        self.transformer = TransformerConv(
            in_channels=in_channels,
            out_channels=in_channels,
            heads=2,
            concat=False,
            dropout=0.2
        )
        self.gcn = GCNConv(in_channels, out_channels, normalize=True)

    def forward(self, x, edge_index):
        """
        Forward pass of the decoder.

        Parameters
        ----------
        x : torch.Tensor
            Node feature matrix of shape [num_nodes, in_channels].
        edge_index : torch.LongTensor
            Graph connectivity in COO format with shape [2, num_edges].

        Returns
        -------
        torch.Tensor
            Reconstructed node features of shape [num_nodes, out_channels].
        """
        x = self.transformer(x, edge_index)
        x = self.gcn(x, edge_index)
        return x


# GCNv2 + GATv2 Encoder
class GCN2GATv2Conv_Encoder(torch.nn.Module):
    """
    Encoder combining GCN2Conv (GCNII) and GATv2Conv.
    GCN2Conv provides deep GCN with initial residual & identity mapping,
    GATv2Conv captures dynamic attention-based interactions.

    Parameters
    ----------
    in_channels : int
        Input feature dimension.
    out_channels : int
        Output feature dimension.
    """
    def __init__(self, in_channels, out_channels):
        super(GCN2GATv2Conv_Encoder, self).__init__()
        self.gcn2 = GCNBlocks_Encoder(in_channels, out_channels, out_channels)
        self.gatv2 = GATv2Conv(
            in_channels=out_channels,
            out_channels=out_channels,
            heads=2,
            dropout=0.2,
            concat=False
        )

    def forward(self, x, edge_index):
        """
        Forward pass of the encoder.

        Parameters
        ----------
        x : torch.Tensor
            Node feature matrix of shape [num_nodes, in_channels].
        edge_index : torch.LongTensor
            Graph connectivity in COO format with shape [2, num_edges].

        Returns
        -------
        torch.Tensor
            Encoded node features of shape [num_nodes, out_channels].
        """
        x = self.gcn2(x, edge_index)          # GCNBlocks_Encoder: x, edge_index
        x = self.gatv2(x, edge_index)
        return x


# GCNv2 + GATv2 Decoder
class GCN2GATv2Conv_Decoder(torch.nn.Module):
    """
    Decoder combining GCN2Conv and GATv2Conv for reconstruction.

    Parameters
    ----------
    in_channels : int
        Input feature dimension (latent representation).
    out_channels : int
        Output feature dimension (original feature size).
    """
    def __init__(self, in_channels, out_channels):
        super(GCN2GATv2Conv_Decoder, self).__init__()
        self.gatv2 = GATv2Conv(
            in_channels=in_channels,
            out_channels=in_channels,
            heads=2,
            dropout=0.2,
            concat=False
        )
        self.lin_x0 = nn.Linear(in_channels, out_channels)
        self.gcn2 = GCN2Conv(out_channels, alpha=0.1, theta=0.5, layer=1, normalize=True)

    def forward(self, x, edge_index):
        """
        Forward pass of the decoder.

        Parameters
        ----------
        x : torch.Tensor
            Node feature matrix of shape [num_nodes, in_channels].
        edge_index : torch.LongTensor
            Graph connectivity in COO format with shape [2, num_edges].

        Returns
        -------
        torch.Tensor
            Reconstructed node features of shape [num_nodes, out_channels].
        """
        x = self.gatv2(x, edge_index)
        x_0 = self.lin_x0(x)                # initial residual features
        x = self.gcn2(x_0, x_0, edge_index)  # GCN2Conv: x, x_0, edge_index
        return x


# ========== GCNBlocks + TransformerConv (GT) ==========

class GCNBlocksTransformer_Encoder(torch.nn.Module):
    """
    Encoder combining GCNBlocks (deep residual GCN) and TransformerConv (GT).
    GCNBlocks captures deep local neighborhood structure with residual connections,
    TransformerConv captures global attention-based interactions.

    Parameters
    ----------
    in_channels : int
        Input feature dimension.
    hidden_channels : int
        Hidden layer dimension for GCNBlocks.
    out_channels : int
        Output feature dimension.
    num_layers : int
        Number of GCN layers in GCNBlocks (default: 2).
    dropout : float
        Dropout probability (default: 0.2).
    heads : int
        Number of attention heads for TransformerConv (default: 2).
    """
    def __init__(self, in_channels, hidden_channels, out_channels,
                 num_layers=2, dropout=0.2, heads=2):
        super(GCNBlocksTransformer_Encoder, self).__init__()

        self.gcn_blocks = GCNBlocks_Encoder(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_layers=num_layers,
            dropout=dropout
        )
        self.transformer = TransformerConv(
            in_channels=out_channels,
            out_channels=out_channels,
            heads=heads,
            concat=False,
            dropout=dropout
        )

    def forward(self, x, edge_index):
        """
        Forward pass of the encoder.

        Parameters
        ----------
        x : torch.Tensor
            Node feature matrix of shape [num_nodes, in_channels].
        edge_index : torch.LongTensor
            Graph connectivity in COO format with shape [2, num_edges].

        Returns
        -------
        torch.Tensor
            Encoded node features of shape [num_nodes, out_channels].
        """
        x = self.gcn_blocks(x, edge_index)
        x = self.transformer(x, edge_index)
        return x


# ========== GIN (Graph Isomorphism Network) ==========

class GINConv_Encoder(torch.nn.Module):
    """
    Encoder based on GIN (Graph Isomorphism Network) convolution.

    GIN uses an MLP to learn injective multiset functions, achieving
    maximum discriminative power equivalent to the 1-WL test.
    Each layer: h_v = MLP((1 + eps) * h_v + sum_{u in N(v)} h_u)

    Reference:
        Xu et al. "How Powerful are Graph Neural Networks?" ICLR 2019.

    Parameters
    ----------
    in_channels : int
        Input feature dimension.
    hidden_channels : int
        Hidden layer dimension for the GIN MLP.
    out_channels : int
        Output feature dimension.
    num_layers : int
        Number of GINConv layers (default: 2).
    dropout : float
        Dropout probability (default: 0.2).
    train_eps : bool
        Whether to make epsilon learnable (default: True).
    """
    def __init__(self, in_channels, hidden_channels, out_channels,
                 num_layers=2, dropout=0.2, train_eps=True):
        super(GINConv_Encoder, self).__init__()
        self.num_layers = num_layers
        self.dropout = dropout

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        for i in range(num_layers):
            if i == 0:
                in_dim = in_channels
                out_dim = hidden_channels if num_layers > 1 else out_channels
            elif i == num_layers - 1:
                in_dim = hidden_channels
                out_dim = out_channels
            else:
                in_dim = hidden_channels
                out_dim = hidden_channels

            mlp = nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.BatchNorm1d(out_dim),
                nn.ReLU(),
                nn.Linear(out_dim, out_dim),
                nn.BatchNorm1d(out_dim),
                nn.ReLU(),
            )
            self.convs.append(GINConv(nn=mlp, train_eps=train_eps))
            self.bns.append(nn.BatchNorm1d(out_dim))

    def forward(self, x, edge_index):
        """
        Forward pass of the encoder.

        Parameters
        ----------
        x : torch.Tensor
            Node feature matrix of shape [num_nodes, in_channels].
        edge_index : torch.LongTensor
            Graph connectivity in COO format with shape [2, num_edges].

        Returns
        -------
        torch.Tensor
            Encoded node features of shape [num_nodes, out_channels].
        """
        for i, (conv, bn) in enumerate(zip(self.convs, self.bns)):
            x = conv(x, edge_index)
            x = bn(x)
            if i != self.num_layers - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class GINConv_Decoder(torch.nn.Module):
    """
    Decoder based on GIN (Graph Isomorphism Network) convolution
    for reconstruction.

    Mirrors the Encoder architecture for symmetric reconstruction
    of node features from latent representations.

    Parameters
    ----------
    in_channels : int
        Input feature dimension (latent representation).
    hidden_channels : int
        Hidden layer dimension for the GIN MLP.
    out_channels : int
        Output feature dimension (original feature size).
    num_layers : int
        Number of GINConv layers (default: 2).
    dropout : float
        Dropout probability (default: 0.2).
    train_eps : bool
        Whether to make epsilon learnable (default: True).
    """
    def __init__(self, in_channels, hidden_channels, out_channels,
                 num_layers=2, dropout=0.2, train_eps=True):
        super(GINConv_Decoder, self).__init__()
        self.num_layers = num_layers
        self.dropout = dropout

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        for i in range(num_layers):
            if i == 0:
                in_dim = in_channels
                out_dim = hidden_channels if num_layers > 1 else out_channels
            elif i == num_layers - 1:
                in_dim = hidden_channels
                out_dim = out_channels
            else:
                in_dim = hidden_channels
                out_dim = hidden_channels

            mlp = nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.BatchNorm1d(out_dim),
                nn.ReLU(),
                nn.Linear(out_dim, out_dim),
                nn.BatchNorm1d(out_dim),
                nn.ReLU(),
            )
            self.convs.append(GINConv(nn=mlp, train_eps=train_eps))
            self.bns.append(nn.BatchNorm1d(out_dim))

    def forward(self, x, edge_index):
        """
        Forward pass of the decoder.

        Parameters
        ----------
        x : torch.Tensor
            Node feature matrix of shape [num_nodes, in_channels].
        edge_index : torch.LongTensor
            Graph connectivity in COO format with shape [2, num_edges].

        Returns
        -------
        torch.Tensor
            Reconstructed node features of shape [num_nodes, out_channels].
        """
        for i, (conv, bn) in enumerate(zip(self.convs, self.bns)):
            x = conv(x, edge_index)
            x = bn(x)
            if i != self.num_layers - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x
