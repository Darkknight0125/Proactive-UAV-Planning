import torch
import torch.nn.functional as F
import numpy as np
import json
import os
import copy
import config
from st_models import HybridSTPredictor
from maddpg_models import ActorNetwork, CriticNetwork

# --- Minimal Environment Mock for RL Training Flow ---
def get_random_uav_states(num_uavs):
    return [np.array([np.random.uniform(0, config.GRID_SIZE[0]), 
                      np.random.uniform(0, config.GRID_SIZE[1]), 
                      100.0]) for _ in range(num_uavs)]

if __name__ == "__main__":
    print("Loading Pre-trained Spatio-Temporal Engine...")
    
    with open("sensor_metadata.json", "r") as f:
        sensors = json.load(f)
    adj_matrix = torch.FloatTensor(np.load("sensor_adj.npy")).to(config.DEVICE)
    sensor_features = np.load("sensor_features.npy")

    # 1. Load and Freeze ST Predictor
    st_predictor = HybridSTPredictor(num_nodes=len(sensors), sensor_coords=sensors).to(config.DEVICE)
    st_predictor.load_state_dict(torch.load(config.ST_MODEL_SAVE_PATH))
    st_predictor.eval() # Crucial: freeze weights and disable dropout

    # 2. Initialize MADDPG Agents (Actors and Centralized Critics)
    print(f"Initializing {config.NUM_UAVS} MADDPG Agents...")
    actors = [ActorNetwork().to(config.DEVICE) for _ in range(config.NUM_UAVS)]
    critics = [CriticNetwork().to(config.DEVICE) for _ in range(config.NUM_UAVS)]
    
    # Target Networks
    target_actors = [copy.deepcopy(a) for a in actors]
    target_critics = [copy.deepcopy(c) for c in critics]
    
    actor_optimizers = [torch.optim.Adam(a.parameters(), lr=config.ACTOR_LR) for a in actors]
    critic_optimizers = [torch.optim.Adam(c.parameters(), lr=config.CRITIC_LR) for c in critics]

    print("Beginning RL Training Phase...")
    # Training Loop (CTDE Paradigm)
    episodes = 500
    for episode in range(episodes):
        # Reset Env
        uav_states = get_random_uav_states(config.NUM_UAVS)
        episode_reward = 0
        
        # Step through the generated time data
        for t in range(config.WINDOW_SIZE, config.TIME_STEPS - config.FORECAST_HORIZON):
            
            # --- PREDICTION PHASE ---
            # Get past window (Batch=1, Seq, Nodes, Channels=1)
            past_graph = sensor_features[t - config.WINDOW_SIZE : t, :, np.newaxis]
            graph_tensor = torch.FloatTensor(past_graph).unsqueeze(0).to(config.DEVICE)
            
            with torch.no_grad():
                # Forecasted Grid Heatmap: (1, 1, 100, 100)
                predicted_grid = st_predictor(graph_tensor, adj_matrix)
            
            # --- ACTION PHASE (Decentralized) ---
            actions = []
            uav_tensors = []
            for i in range(config.NUM_UAVS):
                uav_feat = torch.FloatTensor(uav_states[i]).unsqueeze(0).to(config.DEVICE)
                uav_tensors.append(uav_feat)
                
                # Add Exploration Noise during training
                with torch.no_grad():
                    action = actors[i](predicted_grid, uav_feat)
                    noise = torch.randn_like(action) * 0.1
                    action = torch.clamp(action + noise, -1.0, 1.0)
                    actions.append(action)
                    
            # --- SIMULATE ENVIRONMENT (Physics & Rewards) ---
            # In practice, pass 'actions' to your Gym step() function here to get next_states and rewards.
            # For pipeline completeness, we mock the transition.
            rewards = torch.FloatTensor([[1.0, 1.0, 1.0]]).to(config.DEVICE) # Mock rewards
            next_uav_states = uav_tensors # Mock next states
            
            # --- CRITIC & ACTOR UPDATE PHASE (Centralized) ---
            # Concatenate global arrays for the Centralized Critic
            all_actions_cat = torch.cat(actions, dim=1)
            all_uavs_cat = torch.cat(uav_tensors, dim=1)
            next_uavs_cat = torch.cat(next_uav_states, dim=1)
            
            for i in range(config.NUM_UAVS):
                # 1. Update Critic i
                with torch.no_grad():
                    # Target Actions
                    next_actions = [target_actors[j](predicted_grid, next_uav_states[j]) for j in range(config.NUM_UAVS)]
                    next_actions_cat = torch.cat(next_actions, dim=1)
                    
                    target_q = target_critics[i](predicted_grid, next_uavs_cat, next_actions_cat)
                    y = rewards[:, i].unsqueeze(1) + config.GAMMA * target_q
                    
                current_q = critics[i](predicted_grid, all_uavs_cat, all_actions_cat)
                critic_loss = F.mse_loss(current_q, y)
                
                critic_optimizers[i].zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(critics[i].parameters(), 1.0)
                critic_optimizers[i].step()
                
                # 2. Update Actor i
                # Actor wants to maximize the Centralized Critic's Q-value
                curr_actions = [actors[j](predicted_grid, uav_tensors[j]) if j == i else actions[j].detach() for j in range(config.NUM_UAVS)]
                curr_actions_cat = torch.cat(curr_actions, dim=1)
                
                actor_loss = -critics[i](predicted_grid, all_uavs_cat, curr_actions_cat).mean()
                
                actor_optimizers[i].zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(actors[i].parameters(), 1.0)
                actor_optimizers[i].step()
                
                # 3. Soft Update Target Networks
                for target_param, param in zip(target_actors[i].parameters(), actors[i].parameters()):
                    target_param.data.copy_(target_param.data * (1.0 - config.TAU) + param.data * config.TAU)
                for target_param, param in zip(target_critics[i].parameters(), critics[i].parameters()):
                    target_param.data.copy_(target_param.data * (1.0 - config.TAU) + param.data * config.TAU)

        if (episode + 1) % 10 == 0:
            print(f"Episode {episode+1}/{episodes} completed.")

    # Save trained actors for inference
    os.makedirs(config.ACTOR_SAVE_DIR, exist_ok=True)
    for i, actor in enumerate(actors):
        torch.save(actor.state_dict(), os.path.join(config.ACTOR_SAVE_DIR, f"actor_{i}.pth"))
    print(f"MADDPG Actors saved to {config.ACTOR_SAVE_DIR}")