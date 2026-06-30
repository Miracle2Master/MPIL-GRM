# TriPath-GRN

**TriPath-GRN** — A three-pathway graph contrastive learning model for gene regulatory network inference.

Uses a GCN + RGAT + Mamba triple-encoder architecture with cross-view contrastive loss (NT-Xent / InfoNCE) between node embeddings, designed to infer gene regulatory networks (GRNs) from single-cell transcriptomic data.

## Directory Structure

```
TriPath-GRN/
├── train.py                  # Training entry point
├── run_experience.sh         # Batch experiment script (multi-dataset × multi-run)
├── setup.py                  # Package installation file
├── config/
│   └── params.yml            # Hyperparameter configuration
├── models/                   # Model definitions
│   ├── model.py              # ConstrainedGRN_Contrastive (main model)
│   ├── rgat.py               # RGAT (Relational Graph Attention Network)
│   ├── layers.py             # GNN layers (GATv2 / GIN / SAGE / GCN etc.)
│   ├── conv.py               # PriorGraphEmbeddingModel (Node2Vec prior graph embedding)
│   ├── mamba.py              # BiMAMChannel / SSD_SSM (Mamba state-space model)
│   ├── kan.py                # KANBlockGC (KAN graph convolution block)
│   ├── kan_fusion.py         # KANFusion (KAN fusion module)
│   ├── count_vae.py          # CountVAE (negative binomial VAE)
│   └── vae.py                # VAE (standard VAE)
└── utils/                    # Utility functions
    ├── mi.py                 # build_tf_mask (TF-mask construction)
    ├── evaluation.py         # Evaluation, SavaBestModel (metrics & model saving)
    ├── preprocessing.py      # Data loading and preprocessing
    ├── args.py               # CLI argument parsing
    ├── record.py             # write_to_txt, save_model_artifacts (logging & saving)
    └── recorder.py           # recoder (experiment result recorder)
```

## Dependencies

### Python Version

Python ≥ 3.8

### Core Dependencies

| Package | Purpose |
|---|---|
| `torch` | Deep learning framework |
| `torch_geometric` | Graph neural networks (GCNConv, Node2Vec) |
| `numpy` | Numerical computation |
| `pandas` | Data manipulation |
| `scipy` | Sparse matrices |
| `scikit-learn` | Standardization, evaluation metrics |
| `PyYAML` | YAML config file parsing |
| `tqdm` | Progress bars |

### Installation

```bash
# 1. Create and activate conda environment
conda create -n grn python=3.10 -y
conda activate grn

# 2. Install PyTorch (choose based on your CUDA version)
# CUDA 11.8:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
# CUDA 12.1:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 3. Install PyTorch Geometric
pip install torch_geometric
pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.x+cu118.html

# 4. Install other dependencies
pip install numpy pandas scipy scikit-learn PyYAML tqdm

# 5. Install TriPath-GRN (editable mode)
cd /home/dell/Code/TriPath-GRN
pip install -e .
```

## Data Preparation

Datasets should follow this directory structure (relative to the run-time working directory):

```
{base_path}/
└── Dataset/
    ├── Benchmark Dataset/
    │   └── {net_type}/
    │       └── {cell_type}/
    │           └── TFs+{gene_num}/
    │               ├── BL--ExpressionData.csv    # Expression matrix
    │               ├── TF.csv                    # TF indices
    │               └── Target.csv                # Target gene indices
    ├── train/
    │   └── {cell_type} {gene_num}/
    │       └── Train_set.csv                    # Training edges
    ├── val/
    │   └── {cell_type} {gene_num}/
    │       └── Validation_set.csv               # Validation edges
    └── test/
        └── {cell_type} {gene_num}/
            └── Test_set.csv                     # Test edges
```

Supported datasets: `mDC`, `hESC`, `hHEP`, `mESC`, `mHSC-E`, `mHSC-GM`, `mHSC-L`

## Usage

### 1. Single Run

```bash
cd /home/dell/Code/TriPath-GRN
python train.py --param_file config/params.yml --dataset mDC --net_type STRING --gene_num 500 --seed 42
```

### 2. Batch Experiments

```bash
cd /home/dell/Code/TriPath-GRN
bash run_experience.sh
```

`run_experience.sh` runs 5 rounds of experiments on all datasets. Edit the `datasets` array in the script to select specific datasets.

### 3. CLI Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--param_file` | `config/params.yml` | YAML config file path |
| `--dataset` | `example` | Cell type (mDC, hESC, ...) |
| `--net_type` | `Specific` | Network type (STRING) |
| `--gene_num` | `500` | Number of genes |
| `--seed` | `42` | Random seed |

## Hyperparameters

Edit `config/params.yml`:

```yaml
vae:
  hidden_dims: [256, 128]   # VAE hidden layer dimensions
  latent_dim: 128           # VAE latent space dimension
  dropout: 0.2
  epochs: 100               # VAE training epochs
  lr: 1e-3                  # VAE learning rate
  beta: 1.0                 # KL divergence weight
  batch_size: 128

lr: 0.001                   # GRN model learning rate
epochs: 50                  # GRN training epochs
num_head: 4                 # Number of attention heads (deprecated)
hidden_dim: 64              # Hidden layer dimension
d_model: 32                 # Model embedding dimension
gcn_layers: 2               # Number of GCN layers
gat_layers: 2               # Number of GAT layers (deprecated)
dropout: 0.2                # Dropout rate
batch_size: 1024            # GRN training batch size
loop: true                  # Whether to add self-loops to adjacency matrix
```

### Contrastive Learning Hyperparameters (modify in `train.py`)

```python
LAMBDA_CONTRAST = 0.1   # Contrastive loss weight
TEMPERATURE = 0.10      # NT-Xent temperature coefficient
PROJ_DIM = 16           # Contrastive projection head output dimension
```

## Outputs

After training, the following directories are created under the working directory:

```
{base_path}/
├── result/                    # Evaluation results (AUROC, AUPRC)
├── saved_models/              # Model artifact archives
├── model/                     # Best model checkpoints during training
│   └── {net_type}/{cell_type}/TFs+{gene_num}/
└── logger/                    # Training logs
    └── {date}/{train_or_val}/{model_name}.log
```

## License

This project is for research purposes only.
