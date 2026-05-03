import torch
import torch.nn as nn
import torch.nn.functional as F
import config
import numpy as np

def initialize_weights(m):
    """Orthogonal initialization for stable RL policy training."""
    if isinstance(m, nn.Linear) or isinstance(m, nn.Conv2d):
        nn.init.orthogonal_(m.weight.data, gain=np.sqrt(2))
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0)

class GlobalFeatureExtractor(nn.Module):
    """Compresses the predicted 2D Spatio-Temporal forecast map."""
    def __init__(self):
        super(GlobalFeatureExtractor, self).__init__()
        # E.g., 100x100 -> 50x50 -> 25x25 -> 5x5
        self.conv_net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=5, stride=5),
            nn.ReLU()
        )
        # Based on 100x100 input, the output is 64 channels * 5 * 5 spatial dims = 1600
        self.out_dim = 1600
        self.apply(initialize_weights)

    def forward(self, x):
        features = self.conv_net(x)
        return features.view(features.size(0), -1)

# ==========================================
# DECENTRALIZED ACTOR
# ==========================================
class ActorNetwork(nn.Module):
    def __init__(self):
        super(ActorNetwork, self).__init__()
        self.feature_extractor = GlobalFeatureExtractor()
        
        # Input = Compressed Map + Local UAV features (X, Y, Battery)
        dense_input_dim = self.feature_extractor.out_dim + config.UAV_FEATURE_DIM
        
        self.fc1 = nn.Linear(dense_input_dim, 256)
        self.ln1 = nn.LayerNorm(256)
        self.fc2 = nn.Linear(256, 128)
        self.ln2 = nn.LayerNorm(128)
        
        self.action_out = nn.Linear(128, config.ACTION_DIM)
        self.apply(initialize_weights)

    def forward(self, forecast_map, uav_features):
        map_features = self.feature_extractor(forecast_map)
        x = torch.cat([map_features, uav_features], dim=1)
        
        x = F.relu(self.ln1(self.fc1(x)))
        x = F.relu(self.ln2(self.fc2(x)))
        
        # Tanh maps actions smoothly between [-1, 1] for continuous dx, dy control
        return torch.tanh(self.action_out(x))

# ==========================================
# CENTRALIZED CRITIC
# ==========================================
class CriticNetwork(nn.Module):
    def __init__(self):
        super(CriticNetwork, self).__init__()
        self.feature_extractor = GlobalFeatureExtractor()
        
        # Critic perceives the whole environment:
        # Forecast Map + ALL UAV States + ALL UAV Actions
        total_uav_features = config.UAV_FEATURE_DIM * config.NUM_UAVS
        total_actions = config.ACTION_DIM * config.NUM_UAVS
        
        dense_input_dim = self.feature_extractor.out_dim + total_uav_features + total_actions
        
        self.fc1 = nn.Linear(dense_input_dim, 512)
        self.ln1 = nn.LayerNorm(512)
        self.fc2 = nn.Linear(512, 256)
        self.ln2 = nn.LayerNorm(256)
        
        self.q_out = nn.Linear(256, 1)
        self.apply(initialize_weights)

    def forward(self, forecast_map, all_uav_features, all_actions):
        map_features = self.feature_extractor(forecast_map)
        x = torch.cat([map_features, all_uav_features, all_actions], dim=1)
        
        x = F.relu(self.ln1(self.fc1(x)))
        x = F.relu(self.ln2(self.fc2(x)))
        
        return self.q_out(x)