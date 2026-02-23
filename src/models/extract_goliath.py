# ==============================================================================
# Goliath's Architecture and Embeddings
# Project: Airbnb Bayes vs. DL
# ==============================================================================

import torch
import torch.nn as nn
import pandas as pd
from sklearn.decomposition import PCA
import os

print("[INFO] Initiating Goliath Autopsy...")

# Same arhitechture so we can load weights
class GoliathNet(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, num_numerical):
        super(GoliathNet, self).__init__()
        self.emb = nn.Embedding(num_embeddings, embedding_dim)
        input_dim = embedding_dim + num_numerical
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 1024), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(1024, 512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 1)
        )

# Number of neighborhoods
train_df = pd.read_csv("data/processed/train_stockholm.csv")
num_neighborhoods = int(train_df['group_idx_pytorch'].max()) + 1

model = GoliathNet(num_embeddings=num_neighborhoods, embedding_dim=20, num_numerical=2)
model.load_state_dict(torch.load("output/models/goliath_model.pth", weights_only=True))
model.eval()

# number of params
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"\nGOLIATH ARCHITECTURE SUMMARY")
print(f"Total Parameters: {total_params:,}")
print(f"Trainable Parameters: {trainable_params:,}")
print(f"Regularization: Dropout (0.4 -> 0.3 -> 0.2), L2 Weight Decay (1e-5)")
print(f"------------------------------------\n")

print("Extracting Entity Embeddings and performing PCA...")
embeddings = model.emb.weight.detach().numpy()

# pca squishes 20 dimension to 2
pca = PCA(n_components=2)
emb_2d = pca.fit_transform(embeddings)

# load neighbourhood names
lookup_df = train_df[['group_idx_pytorch', 'neighbourhood_cleansed']].drop_duplicates().sort_values('group_idx_pytorch')
neighborhood_names = lookup_df['neighbourhood_cleansed'].tolist()
# --------------------

pca_df = pd.DataFrame({
    'neighborhood': neighborhood_names,
    'PCA1': emb_2d[:, 0],
    'PCA2': emb_2d[:, 1]
})

os.makedirs("output/tables", exist_ok=True)
pca_df.to_csv("output/tables/goliath_pca_embeddings.csv", index=False)
print("[SUCCESS] Goliath's embeddings successfully extracted and saved to output/tables/goliath_pca_embeddings.csv")