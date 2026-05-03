import torch

# --- Data Generation Config ---
GRID_SIZE = (100, 100)
NUM_SENSORS = 150
NUM_CLUSTERS = 10       # Number of geographic zones (e.g., factories, city centers)
TIME_STEPS = 168   
T_CYCLE = 24           
BETA = 0.9
MAX_UAV_SPEED = 5.0
COVERAGE_RADIUS = 5.0
ROOT_DIR = "data/high/"
DATA_SAVE_PATH = ROOT_DIR + "spatiotemporal_tasks.npy"

# --- Hybrid Spatio-Temporal Model Config ---
WINDOW_SIZE = 24        
FORECAST_HORIZON = 6 
STGCN_CHANNELS = 32    # Hidden channels for Graph Convolutions
CONVLSTM_CHANNELS = 16 # Hidden channels for 2D Grid Convolutions
CONVLSTM_LAYERS = 2

# --- MADDPG RL Config ---
NUM_UAVS = 3
ACTION_DIM = 2         # dx, dy
UAV_FEATURE_DIM = 3    # x, y, battery
RL_BATCH_SIZE = 64
GAMMA = 0.99
TAU = 0.01             # Soft update for target networks
ACTOR_LR = 1e-4
CRITIC_LR = 1e-3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ST_MODEL_SAVE_PATH = "models/hybrid_st_model.pth"
ACTOR_SAVE_DIR = "models/actors/"

# --- Training Config ---
BATCH_SIZE = 16
EPOCHS = 100
LEARNING_RATE = 0.001 # Lowered from 0.01 for stability in complex models

# --- MEC System Config (NEW) ---
UAV_PROCESSING_CAPACITY = 150.0  # Tasks a UAV can process per time step
COVERAGE_RADIUS = 5.0
MAX_UAV_SPEED = 5.0
