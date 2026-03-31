"""Debug full prediction including model"""
import sys
sys.path.insert(0, '/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN')

import numpy as np
import pandas as pd
import torch
from pathlib import Path
from optimized_gnn_models import OptimizedGNN

def construct_topk_graph(pair_embeddings, k=8):
    """构建Top-K稀疏图"""
    seq_len = pair_embeddings.shape[0]
    pair_norms = np.linalg.norm(pair_embeddings, axis=-1)
    edge_features_full = np.zeros((seq_len, seq_len, 128))

    for i in range(seq_len):
        scores = pair_norms[i].copy()
        scores[i] = -np.inf
        top_k_indices = np.argsort(scores)[-k:]
        for j in top_k_indices:
            if scores[j] > -np.inf:
                edge_features_full[i, j] = pair_embeddings[i, j]

    return edge_features_full

# Read first mutation
df = pd.read_csv('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/Candidates_Prediction/SARS-COV2-NTD_binder_all_10874seqs.csv')
mutation_id = df.iloc[0]['mutation_id']
print(f"Testing mutation: {mutation_id}")

# Load ESM2
esm2_dir = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/Candidates_Prediction/candidates_esm2_pt')
mutation_id_upper = '_'.join([
    mutation_id.split('_')[0],
    mutation_id.split('_')[1],
    mutation_id.split('_')[2],
    mutation_id.split('_')[-1].upper()
])
esm2_file = esm2_dir / f"{mutation_id_upper}.pt"
data = torch.load(esm2_file, map_location='cpu')
esm2_emb = data['representations'][32].numpy()
print(f"ESM2 shape: {esm2_emb.shape}")

# Load AF3
af3_dir = Path('/data4/huangyanjie/NCAA/af3_embedding_data/binder_NTD_embeddings/monomer')
af3_file = af3_dir / f"{mutation_id.lower()}_monomer_seed-1_embeddings.npz"
data = np.load(af3_file)
pair_embeddings = data['pair_embeddings']
binder_length = esm2_emb.shape[0]
af3_pair_emb = pair_embeddings[:binder_length, :binder_length, :]
print(f"AF3 pair shape: {af3_pair_emb.shape}")

# Construct graph
edge_features = construct_topk_graph(af3_pair_emb, k=8)
print(f"Edge features shape: {edge_features.shape}")

# Load model
model_path = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/results/optimized_experiments/single_layer_topk8/fold1_best.pth')
print(f"\nLoading model from: {model_path}")
model = OptimizedGNN(
    num_esm2_layers=1,
    esm2_dim=1280,
    edge_dim=128,
    hidden_dim=256,
    num_gnn_layers=2,
    dropout=0.3,
    use_scalar_mix=False
)
checkpoint = torch.load(model_path, map_location='cpu')
print(f"Checkpoint keys: {list(checkpoint.keys())[:5]}")
model.load_state_dict(checkpoint)
model.eval()
print("Model loaded successfully!")

# Prepare input
device = 'cpu'
node_features = torch.FloatTensor(esm2_emb).unsqueeze(0).to(device)
edge_features_tensor = torch.FloatTensor(edge_features).unsqueeze(0).to(device)

seq_len = esm2_emb.shape[0]
edge_index_list = []
for i in range(seq_len):
    for j in range(seq_len):
        if np.linalg.norm(edge_features[i, j]) > 0:
            edge_index_list.append([i, j])

if len(edge_index_list) == 0:
    edge_index_list = [[0, 0]]

edge_index = torch.LongTensor(edge_index_list).T.unsqueeze(0).to(device)
num_edges = torch.LongTensor([len(edge_index_list)]).to(device)

print(f"\nInput shapes:")
print(f"  node_features: {node_features.shape}")
print(f"  edge_features: {edge_features_tensor.shape}")
print(f"  edge_index: {edge_index.shape}")
print(f"  num_edges: {num_edges}")

# Predict
print("\nMaking prediction...")
try:
    with torch.no_grad():
        pred = model(node_features, edge_index, edge_features_tensor, num_edges)
    print(f"Prediction: {pred.item():.4f}")
    print("SUCCESS!")
except Exception as e:
    print(f"ERROR during prediction: {type(e).__name__}: {str(e)}")
    import traceback
    traceback.print_exc()
