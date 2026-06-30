import json
import os

import torch
from datetime import datetime

# base_path = os.getcwd()


def write_to_txt(file_path, net_type, cell_type, gene_num, model_name, auroc, auprc, desc=""):
    if not os.path.exists(os.path.dirname(file_path)):
        os.makedirs(os.path.dirname(file_path))
    with open(file_path, mode='a') as file:
        # Write header (if file is empty)
        if file.tell() == 0:
            file.write("Experimental results record\n")
            file.write(f"Description: {desc}\n")
            file.write("model_name\t\tNet_Type\tCell_Type\tGene_Num\tAUROC\tAUPRC\ttime\n")
            file.write("=======================================")
        current_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        file.write(f"\n{model_name}\t\t{net_type}\t{cell_type}\t{gene_num}\t{auroc:.4f}\t{auprc:.4f}\t{current_time}")


def record(file_path, content):
    with open(file_path, mode='a') as file:
        file.write(content + "\n")


def extract_embeddings(model, x, adj, device):
    """Extract node embeddings from the ConstrainedGRN model

    Args:
        model: ConstrainedGRN model instance
        x: Input features (data_feature)
        adj: Adjacency matrix
        device: torch device

    Returns:
        dict: Containing 'z_mamba', 'pe_emb', 'gat_emd'  embedding dict (all moved to CPU)
    """
    model.eval()
    with torch.no_grad():
        z_mamba = model.encoder(x)
        pe_emb = model.pe(adj)
        gat_emd = model.GAT(x, adj)
    return {
        'z_mamba': z_mamba.cpu(),
        'pe_emb': pe_emb.cpu(),
        'gat_emd': gat_emd.cpu(),
    }


def save_model_artifacts(base_path, net_type, cell_type, model_name,
                         data_feature, model_params, model, adj,
                         embeddings, vae_model):
    """Save model artifacts to saved_models directory

    Args:
        base_path:   Base path
        net_type:    Network type (e.g. 'Specific', 'Non-Specific'）
        cell_type:   Cell type (e.g. 'mESC', 'hESC'）
        model_name:  Model name
        data_feature: Data feature tensor
        model_params: dict, model hyperparameters (gene_nums, in_feature, heads, d_model, hidden_dim,
                      dropout, gcn_layers, gat_layers）
        model:       GRN model instance
        adj:         Adjacency matrix tensor
        embeddings:  Embedding dict returned by extract_embeddings
        vae_model:   VAE model instance
    """
    save_dir = os.path.join(base_path, 'saved_models', net_type, cell_type, model_name)
    os.makedirs(save_dir, exist_ok=True)

    with open(os.path.join(save_dir, "model_params.json"), 'w') as f:
        json.dump(model_params, f, indent=2)

    torch.save(model.state_dict(), os.path.join(save_dir, "grn_model.pt"))
    torch.save(adj.cpu(), os.path.join(save_dir, "adj.pt"))
    torch.save(embeddings, os.path.join(save_dir, "embeddings.pt"))
    torch.save(data_feature.cpu(), os.path.join(save_dir, "data_feature.pt"))
    torch.save(vae_model.state_dict(), os.path.join(save_dir, "vae_model.pt"))

    print(f"\n✅ saved_models/{net_type}/{cell_type}/{model_name}/")
    print(f"   ├── model_params.json")
    print(f"   ├── grn_model.pt / adj.pt / embeddings.pt")
    print(f"   ├── data_feature.pt")
    print(f"   └── vae_model.pt")