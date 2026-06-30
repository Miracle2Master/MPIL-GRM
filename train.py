"""
train.py -- TriPath-GRN training script
=========================================
Uses the ConstrainedGRN_Contrastive model (GCN + RGAT + Mamba triple-pathway),
with cross-view node embedding contrastive loss (NT-Xent/InfoNCE).

Usage:
    python train.py
"""

import os
import random
import warnings

from models.count_vae import CountVAE, reconstruct_and_get_latent, train_count_vae
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader as TorchDataLoader
from tqdm import tqdm
import logging

# ---- Contrastive learning model ----
from models.model import ConstrainedGRN_Contrastive
from utils.mi import build_tf_mask
from datetime import datetime
import torch.nn.functional as F
from torch.nn import BCEWithLogitsLoss

from models.vae import VAE
from utils.evaluation import Evaluation, SavaBestModel
from utils.preprocessing import (
    scRNADataset, load_data, adj2saprse_tensor, Feature_discretization_data
)
from utils.args import parse_args
from utils.record import write_to_txt
# from utiils.record import write_to_txt

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
warnings.filterwarnings(action='ignore', category=FutureWarning)
torch.cuda.empty_cache()
base_path = os.getcwd()
results_dir = os.path.join(base_path, 'result')
save_model_dir = os.path.join(base_path, 'saved_models')
print("Base path:", base_path)
# exit(0)


# ============================================================
# Contrastive learning hyperparameters (adjust here or pass via CLI)
# =====================================================================
re_lamada = 0.1
LAMBDA_CONTRAST = 0.1      # Contrastive loss weight
TEMPERATURE = 0.10          # NT-Xent temperature coefficient
PROJ_DIM = 16               # Contrastive projection head output dimension

# Results path
result_base_path = os.path.join(
    results_dir, 'results.txt'
)

def init(seed):
    print("Initialize seed: {}".format(seed))
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.enabled = False


# def write_to_txt(net_type, cell_type, gene_num, model_name, auroc, auprc,
#                  Description=None):
#     filename = os.path.join(
#         base_path, 'results', f'{model_name}_results',
#         net_type, f"TFs+{gene_num}", model_name + '_results.txt'
#     )
#     if not os.path.exists(os.path.dirname(filename)):
#         os.makedirs(os.path.dirname(filename))
#     print(f"Writing results to {filename}...")
#     with open(filename, mode='a') as file:
#         if file.tell() == 0:
#             file.write("Experimental results record\n")
#             if Description is not None:
#                 file.write(f"Description: {Description}\n")
#             file.write("Test model:\n")
#             file.write("model_name\t \tNet_Type\tCell_Type\tGene_Num\tAUROC\tAUPRC\n")
#             file.write("=======================================")
#         file.write(
#             f"\n{model_name}\t\t{net_type}\t{cell_type}\t"
#             f"{gene_num}\t{auroc:.4f}\t{auprc:.4f}"
#         )

def extract_embeddings(model,latent,x_smo,x_dis, adj, device):
    """Extract node embeddings from the ConstrainedGRN model"""
    from torch_geometric.utils import dense_to_sparse
    model.eval()
    with torch.no_grad():
        if adj.is_sparse:
            adj = adj.to_dense()
        z_mamba = model.encoder(latent)
        pe_emb = model.pe(adj)
        # RGAT requires list of features + list of sparse edge_index (consistent with forward)
        adj_sparse, _ = dense_to_sparse(adj)
        gat_emd, _ = model.gat([x_smo, x_dis], [adj_sparse, adj_sparse])
    return {
        'z_mamba': z_mamba.cpu(),
        'pe_emb': pe_emb.cpu(),
        'gat_emd': gat_emd.cpu(),
    }


def prepare_file_paths(base_path, net_type, cell_type, gene_num):
    exp_file = os.path.join(
        base_path, 'Dataset', 'Benchmark Dataset',
        net_type, cell_type, 'TFs+' + str(gene_num), 'BL--ExpressionData.csv'
    )
    tf_file = os.path.join(
        base_path, 'Dataset', 'Benchmark Dataset',
        net_type, cell_type, 'TFs+' + str(gene_num), 'TF.csv'
    )
    target_file = os.path.join(
        base_path, 'Dataset', 'Benchmark Dataset',
        net_type, cell_type, 'TFs+' + str(gene_num), 'Target.csv'
    )
    train_file = os.path.join(
        base_path, 'Dataset', 'train',
        net_type, cell_type + ' ' + str(gene_num), 'Train_set.csv'
    )
    val_file = os.path.join(
        base_path, 'Dataset', 'val',
        net_type, cell_type + ' ' + str(gene_num), 'Validation_set.csv'
    )
    test_file = os.path.join(
        base_path, 'Dataset', 'test',
        net_type, cell_type + ' ' + str(gene_num), 'Test_set.csv'
    )
    return exp_file, tf_file, target_file, train_file, val_file, test_file


def load_and_process_data(exp_file, tf_file, target_file, device):
    data_input = pd.read_csv(exp_file, index_col=0)
    loader = load_data(data_input)
    feature = loader.exp_data()

    tf = pd.read_csv(tf_file, index_col=0)['index'].values.astype(np.int64)
    target = pd.read_csv(target_file, index_col=0)['index'].values.astype(np.int64)
    feature = torch.from_numpy(feature).to(device)
    tf_mask = build_tf_mask(tf, target).to(device)
    return feature, tf, target, data_input, tf_mask


def prepare_model_and_optimizer(args, feature, device):
    """Initialize the contrastive learning model and optimizer"""
    model = ConstrainedGRN_Contrastive(
        gene_nums=feature.size()[0],
        in_feature=args.vae.latent_dim,
        d_model=args.d_model,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        gcn_layers=args.gcn_layers,
        device=device,
        temperature=TEMPERATURE,
        lambda_contrast=LAMBDA_CONTRAST,
        proj_dim=PROJ_DIM,
    ).to(device)

    optimizer = Adam(model.parameters(), lr=args.lr)
    scheduler = StepLR(optimizer, step_size=5, gamma=0.99)
    loss_BCE = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(1))

    return model, optimizer, scheduler, loss_BCE



def train_vae_model(args,vae, data_input, model_path):
    """Train the VAE model"""
    # train_vae(vae, torch.tensor(data_input.to_numpy(), dtype=torch.float32), epochs=350, lr=0.0005, model_path=model_path+'/VAE_model.pt')
    # # reconstructed_data, _, _ = vae(torch.tensor(data_input.to_numpy(), dtype=torch.float32))

    # # print(f"Reconstructed data shape: {reconstructed_data.shape}")
    # # print(f"Original data shape: {data_input.shape}")
    # data_input = torch.from_numpy(data_input.to_numpy()).float()

    data_input = data_input.values
    model = CountVAE(
        input_dim=data_input.shape[1],      # num_cells
        hidden_dims= args.vae.hidden_dims,  
        latent_dim=args.vae.latent_dim,
        dropout=args.vae.dropout,
        likelihood="nb"            # or "zinb"
        ).to(device)


        # =========================
        # 2. Training
        # =========================
    model = train_count_vae(
            model=model,
            x=data_input,
            epochs=args.vae.epochs,
            batch_size=args.vae.batch_size,
            lr=float(args.vae.lr),
            beta=args.vae.beta,
            device=device
        )


        # =========================
        # 3. Get results
        # =========================
    recon_mean, z, mu, logvar, extra = reconstruct_and_get_latent(
            model=model,
            x=data_input,
            device=device,
            use_mean=False,
            sample_recon=True
        )
    print(f"Reconstructed data shape: {recon_mean.shape}")
    print(f"Original data shape: {z.shape}")
    print(f"Original data shape: {mu.shape}")
    print(f"Original data shape: {data_input.shape}")
    return z, model  # Also return VAE model for saving


def train_GRNs(args, model, train_load,  data_feature,
               discretization_fea, smoothed_fea, adj, validation_data,
               optimizer, scheduler, loss_BCE, device, model_path,
               model_name, test_data, model_result, tf_mask):
    
    # print(f"recon_martrix shape_________: {recon_martrix.shape}")
    """Train GRN (with contrastive loss)"""
    adj_prior = adj.to(device)
    if adj_prior.is_sparse:
        adj_prior = adj_prior.to_dense()
    adj_current = adj_prior.clone()

    best_model = SavaBestModel(model_path, model_name)
    best_loss = np.inf
    count = 0
    best_epoch = 0

    model.train()
    model.pre(adj_current)

    for epoch in range(args.epochs):
        running_loss = 0.0
        running_pred_loss = 0.0
        running_contrast_loss = 0.0
        running_reco_loss = 0.0

        data_loader = TorchDataLoader(
            train_load, batch_size=args.batch_size, shuffle=True, drop_last=False
        )
        loop = tqdm(data_loader, total=len(data_loader))

        model.train()
        for train_x, train_y in loop:
            optimizer.zero_grad()

            train_x = train_x.to(device)
            train_y = train_y.to(device).view(-1, 1).float()

            # ---- Forward pass (train mode: returns contrastive loss) ----
            pred, x_reco, contrast_loss = model(
                data_feature,                
                discretization_fea,
                smoothed_fea,
                adj_current,
                train_x,
                return_contrast_loss=True
            )

            # ---- Prediction loss (BCE: all view predictions + fused prediction) ----
            total_loss = 0
            for p in pred:
                total_loss += loss_BCE(p, train_y)

            # ---- Reconstruction loss ----
            reco_loss = (
                F.mse_loss(x_reco[0], discretization_fea) +
                F.mse_loss(x_reco[1], smoothed_fea)
            )

            # ---- Total loss = BCE + λ_reco * Reco + λ_contrast * Contrast ----
            total_loss = (
                total_loss
                + re_lamada * reco_loss
                + LAMBDA_CONTRAST * contrast_loss
            )

            total_loss.backward()
            optimizer.step()

            running_loss += total_loss.item()
            running_pred_loss += sum(loss_BCE(p, train_y).item() for p in pred)
            running_contrast_loss += contrast_loss.item()
            running_reco_loss += reco_loss.item()

            loop.set_description(
                f'Epoch [{epoch+1}/{args.epochs}] '
                f'Loss:[{running_loss:.3f}] '
                f'Pred:[{running_pred_loss:.3f}] '
                f'Cont:[{running_contrast_loss:.3f}] '
                f'Reco:[{running_reco_loss:.3f}]'
            )

        logger.info(
            f'Epoch [{epoch+1}/{args.epochs}] '
            f'Total:[{running_loss:.3f}] '
            f'Pred:[{running_pred_loss:.3f}] '
            f'Cont:[{running_contrast_loss:.3f}] '
            f'Reco:[{running_reco_loss:.3f}]'
        )
        scheduler.step()

        # ---- Validation (without contrastive loss) ----
        with torch.no_grad():
            model.eval()
            y_val_pred, _ = model(
                 data_feature, discretization_fea, smoothed_fea,
                adj_current, validation_data[:, :-1],
                return_contrast_loss=False
            )
            target_val = validation_data[:, -1].view(-1, 1).to(device).float()
            val_loss = loss_BCE(y_val_pred[-1], target_val)
            print(f"Validation loss: {val_loss:.3f}")

            if val_loss < best_loss:
                count = 0
                best_loss = val_loss
                best_model(val_loss, model)
                best_epoch = epoch + 1
            else:
                count += 1

        if count >= 10:
            print("Early stopping triggered.")
            break

    return best_epoch


def test_GRNs(args, gatformer_model, model_path, model_name,
              latent,  discretization_fea, smoothed_fea, adj, test_data,
              model_result, tf_mask, rember_epoch=False):
    """Test the gene regulatory network"""
    if adj.is_sparse:
        adj = adj.to_dense()

    gatformer_model.load_state_dict(
        torch.load(f"{model_path}/{model_name}.pt", weights_only=False)
    )
    if not os.path.exists(os.path.dirname(model_path)):
        os.makedirs(os.path.dirname(model_path))

    gatformer_model.eval()
    with torch.no_grad():
        score_test, _ = gatformer_model(
            latent, discretization_fea, smoothed_fea,
            adj, test_data[:, :-1],
            return_contrast_loss=False
        )
        score_test = torch.nn.functional.sigmoid(score_test[-1])
        AUROC, AUPRC = Evaluation(
            y_pred=score_test, y_true=test_data[:, -1]
        )

        print(f"test: the AUROC is: {AUROC:.3f}, the AUPRC is: {AUPRC:.3f}")
        logger.info(f"test: the AUROC is: {AUROC:.3f}, the AUPRC is: {AUPRC:.3f}")
        logger.info(f"model path: {model_path}/{model_name}.pt")

        if rember_epoch:
            # write_to_txt(
            #     file_path=os.path.join(result_base_path),
            #     net_type=net_type,
            #     cell_type=cell_type,
            #     gene_num=gene_num,
            #     model_name=model_name,
            #     auroc=AUROC,
            #     auprc=AUPRC,
            #     desc=(
            #         f"Contrastive Learning: λ={LAMBDA_CONTRAST}, "
            #         f"τ={TEMPERATURE}, proj_dim={PROJ_DIM}"
            #     )
            # )
            re.save_results(
                f" AUROC: {AUROC:.4f}, AUPRC: {AUPRC:.4f}"
            )   
            return AUROC+AUPRC
        return 0


def main(args, net_type, cell_type, gene_num, device, model_name,
         train=True, model_result='results.txt'):
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model_path = os.path.join(
        base_path, 'model', net_type, cell_type, f'TFs+{gene_num}'
    )
    if not os.path.exists(model_path):
        os.makedirs(model_path)

    exp_file, tf_file, target_file, train_file, val_file, test_file = \
        prepare_file_paths(base_path, net_type, cell_type, gene_num)
    feature, tf, target, data_input, tf_mask = \
        load_and_process_data(exp_file, tf_file, target_file, device)

    model, optimizer, scheduler, loss_BCE = \
        prepare_model_and_optimizer(args, feature, device)

    vae = VAE(
        input_dim=feature.size()[1], hidden_dim=256,
        latent_dim=feature.size()[1]
    )
    latent, vae_model = train_vae_model(args, vae, data_input, model_path)
    latent = latent.to(device)
    # recon_martrix = recon_martrix.to(device)

    # DataFrame -> Tensor (Mamba encoder requires Tensor input)
    data_input = torch.from_numpy(data_input.values).float().to(device)

    print(f"Latent representation shape: {latent.shape}")
    # print(f"Reconstructed matrix shape: {recon_martrix.shape}")

    # ---- Three-view features ----
    # standard_feature = torch.from_numpy(
    #     StandardScaler().fit_transform(latent.detach().cpu().numpy())
    # ).to(device)
    discretization_fea = Feature_discretization_data(
        pd.DataFrame(latent.detach().cpu().numpy()), 20
    ).to(device)
    smoothed_fea = torch.from_numpy(
        pd.DataFrame(latent.detach().cpu().numpy())
        .rolling(window=3, axis=1, min_periods=1).mean().to_numpy()
    ).to(torch.float32).to(device)

    train_data = pd.read_csv(train_file, index_col=0).values
    validation_data = pd.read_csv(val_file, index_col=0).values
    test_data = pd.read_csv(test_file, index_col=0).values

    train_load = scRNADataset(train_data, feature.shape[0])
    adj = adj2saprse_tensor(
        train_load.Adj_Generate(tf, loop=args.loop)
    ).to(device)

    if train:
        best_epoch = train_GRNs(
            args, model, train_load, 
            latent, discretization_fea, smoothed_fea,
            adj, torch.from_numpy(validation_data).to(device),
            optimizer, scheduler, loss_BCE,
            device, model_path, model_name,
            torch.from_numpy(test_data).to(device),
            model_result, tf_mask
        )
        print(f"Best epoch: {best_epoch}")

    score = test_GRNs(
        args, model, model_path, model_name,
         latent, discretization_fea, smoothed_fea,
        adj, torch.from_numpy(test_data).to(device),
        model_result, tf_mask, rember_epoch=True
    )

    from utils.record import save_model_artifacts
    save_model_path = os.path.join(base_path, 'saved_models',net_type, cell_type, model_name)
    
    model_params = {
        "gene_nums":    int(latent.shape[0]),
        "in_feature":   int(latent.shape[1]),
        "heads":        args.num_head,
        "d_model":      args.d_model,
        "hidden_dim":   args.hidden_dim,
        "dropout":      args.dropout,
        "gcn_layers":   args.gcn_layers,
        "gat_layers":   args.gat_layers,
    }
    embeddings = extract_embeddings(model, latent, discretization_fea, smoothed_fea, adj, device)
    # save_model_artifacts(base_path, net_type, cell_type, model_name,
    #                      data_feature, model_params, model, adj,
    #                      embeddings, vae_model)
    re.save_model(model, model_params, adj, embeddings, latent, vae_model, score)


if __name__ == "__main__":
    import torch
    print(torch.cuda.is_available())
    print(torch.cuda.device_count())
    print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU")
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    args = parse_args()
    seed = args.seed
    net_type, cell_type, gene_num = args.net_type, args.dataset, args.gene_num


    init(seed)

    example_or_val = 't'
    model_result = 'GCN+GAT(ds)+M(latent)+Contrast(Lamda0.1)'
    model_name = f'{model_result}'
    print(
        f"Running with settings - Dataset: {example_or_val}, "
        f"Model: {model_name}, "
        f"λ_contrast={LAMBDA_CONTRAST}, τ={TEMPERATURE}"
    )
    from utils.recorder import recoder
    global re
    re = recoder(model_name, cell_type, net_type, gene_num, results_dir, save_model_dir)

    train = True
    if example_or_val == 't':
        example_or_val = 'train'
    elif example_or_val == 'v':
        example_or_val = 'val'
        train = False
    if model_name == '':
        model_name = 'test_' + datetime.now().strftime('%H_%M_%S')

    log_path = os.path.join(
        base_path, 'logger',
        datetime.now().strftime('%Y_%m_%d'),
        example_or_val, f'{model_name}.log'
    )
    if not os.path.exists(os.path.dirname(log_path)):
        os.makedirs(os.path.dirname(log_path))

    logging.basicConfig(
        level=logging.INFO,
        filename=log_path,
        filemode='w',
        datefmt='%Y/%m/%d %H:%M:%S',
        format='%(asctime)s - %(name)s - %(levelname)s - '
               '%(lineno)d - %(module)s - %(message)s'
    )
    logger = logging.getLogger(__name__)
    logger.info(os.getcwd())
    logger.info("Base path: %s", base_path)
    logger.info(
        f"Contrastive Learning Config: λ={LAMBDA_CONTRAST}, "
        f"τ={TEMPERATURE}, proj_dim={PROJ_DIM}"
    )

    main(args, net_type, cell_type, gene_num, device, model_name,
         train=True, model_result=model_result)
