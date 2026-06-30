import torch
from torch import nn
from torch.nn import Parameter
from models.layers import GATv2Conv_Decoder, GATv2Conv_Encoder, GATv2Conv_Encoder2, GATv2Conv_Decoder2, GCN2GATv2Conv_Decoder, GCN2GATv2Conv_Encoder, GINConv_Decoder, GINConv_Encoder,SAGEConv_Encoder, SAGEConv_Decoder,  GCNBlocksTransformer_Encoder,GCNTransformerConv_Decoder,GCN2Conv_Encoder, GCN2Conv_Decoder
import torch.nn.functional as F

class RGAT(nn.Module):
    def __init__(self,
                 feature_dim,
                 hidden_dim,
                 out_dim,
                 data_num,
                 Conv_Encoder=GATv2Conv_Encoder2,
                 Conv_Decoder=GATv2Conv_Decoder2,
                 device='cpu'):
        super(RGAT, self).__init__()

        # One encoder per modality
        self.encoders = nn.ModuleList([Conv_Encoder(feature_dim,hidden_dim).to(device) for _ in range(data_num)])
        self.fc = nn.Linear(hidden_dim * data_num, out_dim)

        # One decoder per modality (Input is out_dim after fc fusion, output reconstructs to original feature_dim)
        self.decoders = nn.ModuleList([Conv_Decoder(out_dim, feature_dim).to(device) for _ in range(data_num)])

    def forward(self, features, edge_indexs):
        '''
            features: list of [N, feature_dim]
            edge_indexs: list of [N,N]
        '''
        # print("Edge shape", [edge_index.shape for edge_index in edge_indexs])

        # Encode each modality
        x = [encoder(feature, edge_index) for encoder, feature, edge_index in zip(self.encoders, features, edge_indexs)]

        # Concatenate or directly project
        if len(x) == 1:
            z = self.fc(x[0])
        else:
            z = self.fc(torch.cat(x, dim=1))

        # Decode each modality
        x_rec = [decoder(z, edge_index) for decoder, edge_index in zip(self.decoders, edge_indexs)]
        return z , x_rec