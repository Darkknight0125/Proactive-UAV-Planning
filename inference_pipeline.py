import torch
import numpy as np
import json
import os
import config
from st_models import HybridSTPredictor
from maddpg_models import ActorNetwork

class ProactiveDecisionEngine:
    def __init__(self, st_model_path=config.ST_MODEL_SAVE_PATH, actor_dir=config.ACTOR_SAVE_DIR):
        """
        The unified AI Brain. Loads the Hybrid ST Predictor and all Decentralized Actors.
        """
        self.device = config.DEVICE
        self.num_uavs = config.NUM_UAVS
        
        # 1. Load Metadata & Graph Structures
        print("Initializing Proactive Decision Engine...")
        with open("sensor_metadata.json", "r") as f:
            self.sensors = json.load(f)
        self.adj_matrix = torch.FloatTensor(np.load("sensor_adj.npy")).to(self.device)
        
        # 2. Initialize and Load ST Engine
        self.predictor = HybridSTPredictor(num_nodes=len(self.sensors), sensor_coords=self.sensors).to(self.device)
        if not os.path.exists(st_model_path):
            raise FileNotFoundError(f"ST Model weights not found at {st_model_path}")
        self.predictor.load_state_dict(torch.load(st_model_path, map_location=self.device))
        self.predictor.eval()
        
        # 3. Initialize and Load MADDPG Actors
        self.actors = []
        for i in range(self.num_uavs):
            actor = ActorNetwork().to(self.device)
            weight_path = os.path.join(actor_dir, f"actor_{i}.pth")
            if os.path.exists(weight_path):
                actor.load_state_dict(torch.load(weight_path, map_location=self.device))
            else:
                print(f"[Warning] Weights for Agent {i} not found. Using untrained policy.")
            actor.eval()
            self.actors.append(actor)
            
        print("Engine Ready for Real-Time Inference.")

    def get_actions(self, past_graph_window, uav_states):
        """
        Takes raw environment state and returns continuous movement vectors (dx, dy).
        
        past_graph_window: NumPy array of shape (WINDOW_SIZE, NUM_SENSORS)
        uav_states: List of dicts, e.g., [{'pos': [x, y], 'battery': 85.0}, ...]
        """
        with torch.no_grad():
            # 1. Format Graph Input -> (Batch=1, Seq, Nodes, Channels=1)
            graph_tensor = torch.FloatTensor(past_graph_window).unsqueeze(-1).unsqueeze(0).to(self.device)
            
            # 2. Predict the 2D Heatmap Forecast
            future_grid = self.predictor(graph_tensor, self.adj_matrix)
            
            actions = []
            # 3. Decentralized Execution: Each UAV computes its own trajectory
            for i in range(self.num_uavs):
                uav = uav_states[i]
                features = np.array([uav['pos'][0], uav['pos'][1], uav['battery']])
                feature_tensor = torch.FloatTensor(features).unsqueeze(0).to(self.device)
                
                # Pass through the CNN Extractor + MLP Actor
                action_tensor = self.actors[i](future_grid, feature_tensor)
                
                # Squeeze to 1D NumPy array [dx, dy]
                actions.append(action_tensor.squeeze().cpu().numpy())
                
        return actions

# --- Example Pipeline Execution ---
if __name__ == "__main__":
    try:
        engine = ProactiveDecisionEngine()
        
        # Mocking an incoming live data stream for the past WINDOW_SIZE steps
        live_graph_data = np.random.poisson(lam=2.0, size=(config.WINDOW_SIZE, config.NUM_SENSORS))
        
        live_uav_telemetry = [
            {'id': 0, 'pos': [15.5, 20.2], 'battery': 95.0},
            {'id': 1, 'pos': [50.0, 50.0], 'battery': 88.2},
            {'id': 2, 'pos': [80.1, 10.5], 'battery': 42.5}
        ]
        
        # Execute the pipeline
        flight_vectors = engine.get_actions(live_graph_data, live_uav_telemetry)
        
        print("\n--- Inference Output ---")
        for i, vector in enumerate(flight_vectors):
            print(f"UAV {i} Vector: dx={vector[0]:.4f}, dy={vector[1]:.4f}")
            
    except Exception as e:
        print(f"Pipeline Error: {e}")
        print("Ensure you have run both training scripts to generate the saved weights.")