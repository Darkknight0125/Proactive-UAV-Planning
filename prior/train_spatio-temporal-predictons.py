import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import config
from ConvLSTM import ConvLSTM

def create_sliding_windows(task_tensor, window_size=config.WINDOW_SIZE, forecast_horizon=config.FORECAST_HORIZON):
    x_windows, y_targets = [], []
    time_steps = task_tensor.shape[0]
    for i in range(time_steps - window_size - forecast_horizon + 1):
        x = task_tensor[i : i + window_size, np.newaxis, :, :] 
        y = task_tensor[i + window_size + forecast_horizon - 1, np.newaxis, :, :]
        x_windows.append(x)
        y_targets.append(y)
    return torch.FloatTensor(np.array(x_windows)), torch.FloatTensor(np.array(y_targets))

if __name__ == "__main__":
    print(f"Loading data from {config.DATA_SAVE_PATH}...")
    tasks = np.load(config.DATA_SAVE_PATH)
    
    # Simple 80/20 train-val split for production readiness
    split_idx = int(len(tasks) * 0.8)
    train_tasks, val_tasks = tasks[:split_idx], tasks[split_idx:]
    
    x_train, y_train = create_sliding_windows(train_tasks)
    
    model = ConvLSTM(input_dim=1, hidden_dim=config.CONVLSTM_HIDDEN_DIM, 
                     kernel_size=(3, 3), num_layers=config.CONVLSTM_LAYERS).to(config.DEVICE)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)

    print("Starting production training...")
    for epoch in range(config.EPOCHS):
        model.train()
        epoch_loss = 0.0
        
        for i in range(0, len(x_train), config.BATCH_SIZE):
            batch_x = x_train[i : i + config.BATCH_SIZE].to(config.DEVICE)
            batch_y = y_train[i : i + config.BATCH_SIZE].to(config.DEVICE)
            
            optimizer.zero_grad()
            predictions = model(batch_x)
            loss = criterion(predictions, batch_y)
            loss.backward()
            
            # Gradient clipping prevents exploding gradients in LSTMs
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()
            
        avg_loss = epoch_loss / (len(x_train) / config.BATCH_SIZE)
        scheduler.step(avg_loss)
        
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{config.EPOCHS} | Train MSE: {avg_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")

    torch.save(model.state_dict(), config.MODEL_SAVE_PATH)
    print(f"Training complete. Model saved to {config.MODEL_SAVE_PATH}")