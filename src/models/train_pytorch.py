# ==============================================================================
# TRAINING SCRIPT: Deep Neural Network (Goliath)
# Project: Airbnb Bayes vs. DL
#
# Description:
#   1. Loads the train and test datasets.
#   2. Trains a deep MLP (1024 -> 512 -> 256) with Entity Embeddings and Dropout.
#   3. Evaluates on the test set and saves predictions for comparison.
# ==============================================================================

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import os
import time

# SETUP
print("[INFO] Initializing PyTorch environment...")
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == 'cuda':
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = True 
    print(f"[INFO] Using GPU: {torch.cuda.get_device_name(0)}")
else:
    print("[WARNING] GPU not found. Using CPU.")

# File paths
PATH_TRAIN = "data/processed/train_stockholm.csv"
PATH_TEST  = "data/processed/test_stockholm.csv"
PATH_MODEL_OUT = "output/models/goliath_model.pth"
PATH_PREDS_OUT = "output/tables/pytorch_predictions.csv"

# DATA LOADING & PREPROCESSING
print("[INFO] Loading data...")
train_df = pd.read_csv(PATH_TRAIN)
test_df  = pd.read_csv(PATH_TEST)

# Define feature columns based on R preprocessing
cat_col = 'group_idx_pytorch'
target_col = 'log_price'

# Number of unique neighborhoods
num_neighborhoods = int(train_df[cat_col].max()) + 1
print(f"[INFO] Found {num_neighborhoods} neighborhoods.")

# Scale 'log_accommodates'. 
scaler = StandardScaler()
train_acc_scaled = scaler.fit_transform(train_df[['log_accommodates']])
test_acc_scaled  = scaler.transform(test_df[['log_accommodates']])

# Combine the scaled accommodates with the pre-scaled ratings
train_num_features = np.hstack((train_acc_scaled, train_df[['rating_scaled']].values))
test_num_features  = np.hstack((test_acc_scaled, test_df[['rating_scaled']].values))



# PYTORCH DATASETS & DATALOADERS
class AirbnbDataset(Dataset):
    def __init__(self, cat_data, num_data, targets, ids):
        self.cat_data = torch.LongTensor(cat_data)
        self.num_data = torch.FloatTensor(num_data)
        self.targets  = torch.FloatTensor(targets).view(-1, 1)
        self.ids      = ids

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return self.cat_data[idx], self.num_data[idx], self.targets[idx], self.ids[idx]

train_dataset = AirbnbDataset(train_df[cat_col].values, train_num_features, train_df[target_col].values, train_df['id'].values)
test_dataset  = AirbnbDataset(test_df[cat_col].values, test_num_features, test_df[target_col].values, test_df['id'].values)

batch_size = 256
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)



# MODEL ARCHITECTURE
class GoliathNet(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, num_numerical):
        super(GoliathNet, self).__init__()
        
        # Entity Embedding Layer maps categorical ID to a dense vector
        self.emb = nn.Embedding(num_embeddings, embedding_dim)
        
        # Deep MLP architecture 
        input_dim = embedding_dim + num_numerical
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.ReLU(),
            nn.Dropout(0.4),
            
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(256, 1)
        )
        
    def forward(self, x_cat, x_num):
        x_emb = self.emb(x_cat)
        x_combined = torch.cat([x_emb, x_num], dim=1)
        return self.mlp(x_combined)

# Initialize model
model = GoliathNet(num_embeddings=num_neighborhoods, embedding_dim=20, num_numerical=2)
model.to(device)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-5)



# TRAINING LOOP AND ANIMATION
epochs = 1000
print(f"Starting training Goliath (Epochs: {epochs})...")
start_time = time.time()

# ANIOMATION
animation_snapshots = []
capture_epochs = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 30, 50, 100, 250, 500, 1000] 

# LOOP
for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    
    for cat_batch, num_batch, target_batch, _ in train_loader:
        cat_batch, num_batch, target_batch = cat_batch.to(device), num_batch.to(device), target_batch.to(device)
        
        optimizer.zero_grad()
        outputs = model(cat_batch, num_batch)
        loss = criterion(outputs, target_batch)
        
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        
    if (epoch + 1) % 30 == 0:
        avg_loss = running_loss / len(train_loader)
        print(f"   Epoch {epoch+1:03d}/{epochs} | Train MSE Loss: {avg_loss:.4f}")

    # GET ANIMATION DATA (GEMINI DID THIS)
    current_ep = epoch + 1
    if current_ep in capture_epochs:
        model.eval()
        all_preds_snap = []
        with torch.no_grad():
            # test loader has shuffle false so predictions come in right order
            for cat_batch, num_batch, _, _ in test_loader:
                cat_batch, num_batch = cat_batch.to(device), num_batch.to(device)
                preds = model(cat_batch, num_batch)
                all_preds_snap.extend(preds.cpu().numpy().flatten())
        
        # copy test data
        snap_df = test_df[['id', 'latitude', 'longitude', target_col]].copy()
        snap_df['epoch'] = current_ep
        
        # back to kronor
        snap_df['predicted_sek'] = np.exp(all_preds_snap)
        snap_df['true_price_sek'] = np.exp(snap_df[target_col])
        
        # count error
        snap_df['absolute_error'] = np.abs(snap_df['true_price_sek'] - snap_df['predicted_sek'])
        
        animation_snapshots.append(snap_df)
    # ANIMATION STUFF ENDS

train_time = time.time() - start_time
print(f"[INFO] Training completed in {train_time:.2f} seconds.")

# SAVE ANIMATION
animation_df = pd.concat(animation_snapshots, ignore_index=True)
anim_path = "output/tables/animation_data.csv"
os.makedirs(os.path.dirname(anim_path), exist_ok=True)
animation_df.to_csv(anim_path, index=False)
print(f"Animation data saved to {anim_path}")

# Save the model
os.makedirs(os.path.dirname(PATH_MODEL_OUT), exist_ok=True)
torch.save(model.state_dict(), PATH_MODEL_OUT)
print(f"[SUCCESS] Model saved to {PATH_MODEL_OUT}")



# EVALUATION & SAVING PREDICTIONS
print("[INFO] Generating predictions for the test set...")
model.eval()
all_preds = []
all_ids = []
all_targets = []

with torch.no_grad():
    for cat_batch, num_batch, target_batch, id_batch in test_loader:
        cat_batch, num_batch = cat_batch.to(device), num_batch.to(device)
        preds = model(cat_batch, num_batch)
        
        all_preds.extend(preds.cpu().numpy().flatten())
        all_ids.extend(id_batch.numpy())
        all_targets.extend(target_batch.numpy().flatten())

# Calculate strict Test MAE for terminal output
sigma_dnn = np.std(np.array(all_targets) - np.array(all_preds))
predictions_sek = np.exp(all_preds + 0.5 * sigma_dnn**2)
targets_sek = np.exp(all_targets)
mae = np.mean(np.abs(predictions_sek - targets_sek))
print(f"\n[RESULT] Goliath Final Test MAE: {mae:.2f} SEK")

# Create a DataFrame for R comparison
results_df = pd.DataFrame({
    'id': all_ids,
    'dnn_pred_sek': predictions_sek
})

os.makedirs(os.path.dirname(PATH_PREDS_OUT), exist_ok=True)
results_df.to_csv(PATH_PREDS_OUT, index=False)

print(f"[SUCCESS] Deep Learning pipeline finished.")
print(f"          Predictions saved to {PATH_PREDS_OUT}")