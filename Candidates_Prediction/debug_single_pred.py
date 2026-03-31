"""Debug single prediction"""
import sys
sys.path.insert(0, '/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN')

import numpy as np
import pandas as pd
import torch
from pathlib import Path
from optimized_gnn_models import OptimizedGNN

# Read first mutation
df = pd.read_csv('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/Candidates_Prediction/SARS-COV2-NTD_binder_all_10874seqs.csv')
mutation_id = df.iloc[0]['mutation_id']
print(f"Testing mutation: {mutation_id}")

# Try to load ESM2 file
esm2_dir = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/Candidates_Prediction/candidates_esm2_pt')

mutation_id_upper = '_'.join([
    mutation_id.split('_')[0],
    mutation_id.split('_')[1],
    mutation_id.split('_')[2],
    mutation_id.split('_')[-1].upper()
])

esm2_file = esm2_dir / f"{mutation_id_upper}.pt"
print(f"ESM2 file (upper): {esm2_file}")
print(f"ESM2 file exists (upper): {esm2_file.exists()}")

if not esm2_file.exists():
    esm2_file = esm2_dir / f"{mutation_id}.pt"
    print(f"ESM2 file (original): {esm2_file}")
    print(f"ESM2 file exists (original): {esm2_file.exists()}")

if esm2_file.exists():
    data = torch.load(esm2_file, map_location='cpu')
    esm2_emb = data['representations'][32].numpy()
    print(f"ESM2 embedding shape: {esm2_emb.shape}")
else:
    print("ERROR: ESM2 file not found!")
    sys.exit(1)

# Try to load AF3 file
af3_dir = Path('/data4/huangyanjie/NCAA/af3_embedding_data/binder_NTD_embeddings/monomer')
af3_file = af3_dir / f"{mutation_id.lower()}_monomer_seed-1_embeddings.npz"
print(f"\nAF3 file: {af3_file}")
print(f"AF3 file exists: {af3_file.exists()}")

if af3_file.exists():
    data = np.load(af3_file)
    pair_embeddings = data['pair_embeddings']
    binder_length = esm2_emb.shape[0]
    binder_pair = pair_embeddings[:binder_length, :binder_length, :]
    print(f"AF3 pair embedding shape: {binder_pair.shape}")
else:
    print("ERROR: AF3 file not found!")
    # List similar files
    print("\nSearching for similar AF3 files:")
    pattern = f"{mutation_id.lower()}*"
    import glob
    similar = glob.glob(str(af3_dir / pattern))
    for f in similar[:5]:
        print(f"  - {Path(f).name}")
