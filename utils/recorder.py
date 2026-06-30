import os
import json
import time
import torch
class recoder:
    def __init__(self, model_name, cell_type, net_type, gene_num, results_dir, save_model_dir):
        self.model_name = model_name
        self.cell_type = cell_type
        self.net_type = net_type
        self.gene_num = gene_num
        self.save_model_dir = os.path.join(save_model_dir, net_type, cell_type,f"{gene_num}_{model_name}")
        os.makedirs(self.save_model_dir, exist_ok=True)

        self.results_path = os.path.join(results_dir, model_name+".txt")
        os.makedirs(os.path.dirname(self.results_path), exist_ok=True)

        self.best_score = float('-inf')

    def save_results(self, results_str):
        with open(self.results_path, 'a') as f:
            f.write(f"{self.model_name} \t {self.net_type} \t {self.cell_type} \t tfs+{self.gene_num} \t {results_str} \t {time.strftime('%Y-%m-%d %H:%M:%S')} \n")
        print(f"Results saved to {self.results_path}")
    
    def save_model(self, model, model_params,adj, embeddings, data_feature, vae_model,score):
        if score > self.best_score:
            self.best_score = score
            # os.makedirs(self.save_model_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(self.save_model_dir, "grn_model.pt"))
            with open(os.path.join(self.save_model_dir, "model_params.json"), 'w') as f:
                json.dump(model_params, f, indent=2)
            torch.save(adj.cpu(), os.path.join(self.save_model_dir, "adj.pt"))
            torch.save(embeddings, os.path.join(self.save_model_dir, "embeddings.pt"))
            torch.save(data_feature.cpu(), os.path.join(self.save_model_dir, "data_feature.pt"))
            torch.save(vae_model.state_dict(), os.path.join(self.save_model_dir, "vae_model.pt"))
            print(f"Model artifacts saved to {self.save_model_dir}")