import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import json
import os
import config
from st_models import HybridSTPredictor
import traceback

SENSOR_FEATURES_PATH = os.path.join(config.ROOT_DIR, "sensor_features.npy")
SENSOR_ADJ_PATH = os.path.join(config.ROOT_DIR, "sensor_adj.npy")
SENSOR_METADATA_PATH = os.path.join(config.ROOT_DIR, "sensor_metadata.json")

def create_hybrid_windows(graph_data, grid_data, window_size=config.WINDOW_SIZE, horizon=config.FORECAST_HORIZON):
    """
    X: Graph features of past 'window_size' steps. Shape: (Seq, Nodes, 1)
    Y: 2D Grid of 'horizon' future step. Shape: (1, Grid_X, Grid_Y)
    """
    x_windows, y_targets = [], []
    time_steps = graph_data.shape[0]
    
    for i in range(time_steps - window_size - horizon + 1):
        # Input: Graph Data -> Expand dims to add the channel feature (1)
        x = graph_data[i : i + window_size, :, np.newaxis] 
        
        # Target: Grid Data -> Expand dims to add channel feature (1)
        y = grid_data[i + window_size + horizon - 1, np.newaxis, :, :]
        
        x_windows.append(x)
        y_targets.append(y)
        
    return torch.FloatTensor(np.array(x_windows)), torch.FloatTensor(np.array(y_targets))

if __name__ == "__main__":
    print("Loading Graph and Grid datasets...")
    # Load the datasets generated in the previous step
    sensor_features = np.load(SENSOR_FEATURES_PATH) # (Time, N)
    sensor_adj = np.load(SENSOR_ADJ_PATH)           # (N, N)
    task_grid = np.load(config.DATA_SAVE_PATH)      # (Time, X, Y)
    
    with open(SENSOR_METADATA_PATH, "r") as f:
        sensors = json.load(f)

    # Prepare sliding windows
    x_data, y_data = create_hybrid_windows(sensor_features, task_grid)
    adj_tensor = torch.FloatTensor(sensor_adj).to(config.DEVICE)
    print("x_data shape:", x_data.shape)
    print("y_data shape:", y_data.shape)
    print("Adj shape:", adj_tensor.shape)

    # Initialize the Hybrid Model
    print("Initializing Hybrid ST-Predictor...")
    model = HybridSTPredictor(num_nodes=len(sensors), sensor_coords=sensors).to(config.DEVICE)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)

    print("Starting Spatio-Temporal Training...")
    model.train()
    
    try:
        for epoch in range(config.EPOCHS):
            print(epoch)
            epoch_loss = 0.0
            
            for i in range(0, len(x_data), config.RL_BATCH_SIZE): # Reuse batch size from config
                batch_x = x_data[i : i + config.RL_BATCH_SIZE].to(config.DEVICE)
                batch_y = y_data[i : i + config.RL_BATCH_SIZE].to(config.DEVICE)
                print("Batch X:", batch_x.shape)
                print("Batch Y:", batch_y.shape)
                
                optimizer.zero_grad()
                
                # Forward Pass (requires both features and adjacency matrix)
                predictions = model(batch_x, adj_tensor)
                
                loss = criterion(predictions, batch_y)
                loss.backward()
                
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                epoch_loss += loss.item()
                
            avg_loss = epoch_loss / (len(x_data) / config.RL_BATCH_SIZE)
            scheduler.step(avg_loss)
            
            
            print(f"Epoch {epoch+1:03d}/{config.EPOCHS} | MSE Loss: {avg_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")
    except Exception as e:
        print("Error occurred:")
        traceback.print_exc()

    os.makedirs(os.path.dirname(config.ST_MODEL_SAVE_PATH), exist_ok=True)
    torch.save(model.state_dict(), config.ST_MODEL_SAVE_PATH)
    print(f"ST Model successfully saved to {config.ST_MODEL_SAVE_PATH}")