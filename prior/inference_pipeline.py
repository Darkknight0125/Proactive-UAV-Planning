import torch
import numpy as np
import os
import config
from ConvLSTM import ConvLSTM
from MADDPG import ActorNetwork

class StatePredictorWrapper:
    def __init__(self, model_path=config.MODEL_SAVE_PATH):
        self.device = config.DEVICE
        self.model = ConvLSTM(input_dim=1, hidden_dim=config.CONVLSTM_HIDDEN_DIM, 
                              kernel_size=(3, 3), num_layers=config.CONVLSTM_LAYERS).to(self.device)
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model weights not found at {model_path}.")
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval() 

    def predict_next_heatmap(self, past_window):
        with torch.no_grad():
            input_tensor = torch.FloatTensor(past_window).unsqueeze(0).unsqueeze(2).to(self.device)
            predicted_heatmap = self.model(input_tensor)
            return predicted_heatmap.squeeze().cpu().numpy()

class ProactiveDecisionEngine:
    def __init__(self, num_uavs=3, action_dim=2, actor_weights_dir="models/actors/"):
        self.device = config.DEVICE
        self.num_uavs = num_uavs
        self.predictor = StatePredictorWrapper()
        
        # UAV stats: X, Y, Battery
        self.uav_feature_dim = 3 
        
        self.actors = []
        for i in range(num_uavs):
            actor = ActorNetwork(self.uav_feature_dim, action_dim).to(self.device)
            weight_path = os.path.join(actor_weights_dir, f"actor_{i}.pth")
            if os.path.exists(weight_path):
                actor.load_state_dict(torch.load(weight_path, map_location=self.device))
            actor.eval()
            self.actors.append(actor)

    def get_actions(self, past_window, uav_states):
        future_heatmap = self.predictor.predict_next_heatmap(past_window)
        
        actions = []
        with torch.no_grad():
            # Convert heatmap for CNN [Batch, Channel, X, Y]
            heatmap_tensor = torch.FloatTensor(future_heatmap).unsqueeze(0).unsqueeze(0).to(self.device)
            
            for i in range(self.num_uavs):
                uav = uav_states[i]
                features = np.array([uav['pos'][0], uav['pos'][1], uav['battery']])
                feature_tensor = torch.FloatTensor(features).unsqueeze(0).to(self.device)
                
                action_tensor = self.actors[i](heatmap_tensor, feature_tensor)
                actions.append(action_tensor.squeeze().cpu().numpy())
            
        return actions