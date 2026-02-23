# ==============================================================================
# 3D Latent Space of Entity Embeddings
# ==============================================================================

import torch
import torch.nn as nn
import pandas as pd
from sklearn.decomposition import PCA
import plotly.express as px
import os

# define the same architechture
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

# load data and model
train_df = pd.read_csv("data/processed/train_stockholm.csv")
num_neighborhoods = int(train_df['group_idx_pytorch'].max()) + 1

model = GoliathNet(num_embeddings=num_neighborhoods, embedding_dim=20, num_numerical=2)
model.load_state_dict(torch.load("output/models/goliath_model.pth", weights_only=True))
model.eval()

lookup_df = train_df[['group_idx_pytorch', 'neighbourhood_cleansed']].drop_duplicates().sort_values('group_idx_pytorch')
neighborhood_names = lookup_df['neighbourhood_cleansed'].tolist()

embeddings = model.emb.weight.detach().numpy()

# 3D PCA -projection
pca = PCA(n_components=3)
emb_3d = pca.fit_transform(embeddings)

pca_df = pd.DataFrame({
    'Neighborhood': neighborhood_names,
    'PCA1': emb_3d[:, 0],
    'PCA2': emb_3d[:, 1],
    'PCA3': emb_3d[:, 2]
})

# interactive figure
fig = px.scatter_3d(
    pca_df, x='PCA1', y='PCA2', z='PCA3',
    color='Neighborhood', 
    text='Neighborhood',
    title="Goliath's Mind: 3D Latent Space of Stockholm Neighborhoods",
    template="plotly_dark"
)

fig.update_traces(textposition='top center', marker=dict(size=8, line=dict(width=2, color='DarkSlateGrey')))
fig.update_layout(showlegend=False) 

os.makedirs("output/figures", exist_ok=True)
output_path = "output/figures/goliath_3d_embeddings.html"
fig.write_html(output_path)
print(f"[SUCCESS] 3D visualization saved to {output_path}. Open it in your web browser!")