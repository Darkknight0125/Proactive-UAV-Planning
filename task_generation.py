import numpy as np
import config
import json
import os

def generate_sensor_network(grid_size=config.GRID_SIZE, num_sensors=config.NUM_SENSORS, num_clusters=config.NUM_CLUSTERS):
    X_dim, Y_dim = grid_size
    sensors = []
    
    cluster_centers = []
    for _ in range(num_clusters):
        cx = np.random.randint(X_dim * 0.1, X_dim * 0.9)
        cy = np.random.randint(Y_dim * 0.1, Y_dim * 0.9)
        cluster_centers.append((cx, cy))
        
    sensors_per_cluster = num_sensors // num_clusters
    remainder = num_sensors % num_clusters
    
    sensor_id = 0
    for c_idx, (cx, cy) in enumerate(cluster_centers):
        count = sensors_per_cluster + (remainder if c_idx == 0 else 0)
        
        spread = np.random.uniform(X_dim * 0.02, X_dim * 0.08)
        cluster_phase = np.random.uniform(0, 2 * np.pi)
        
        # Increased base amplitude so the peaks are high enough to trigger the "red" visual,
        # but the new math below will ensure they drop to 0 during off-peak hours.
        cluster_base_amp = np.random.uniform(8.0, 20.0) 
        
        for _ in range(count):
            x = int(np.clip(np.random.normal(cx, spread), 0, X_dim - 1))
            y = int(np.clip(np.random.normal(cy, spread), 0, Y_dim - 1))
            
            phase = cluster_phase + np.random.normal(0, 0.5)
            # Ensure no node has a peak amplitude less than 3
            amp = max(3.0, cluster_base_amp + np.random.normal(0, 3.0)) 
            
            sensors.append({
                'id': sensor_id,
                'cluster': c_idx,
                'x': x,
                'y': y,
                'amp': amp,
                'phase': phase
            })
            sensor_id += 1
            
    return sensors

def generate_sensor_tasks(sensors, time_steps=config.TIME_STEPS, T=config.T_CYCLE, beta=config.BETA):
    num_sensors = len(sensors)
    lambda_graph = np.zeros((time_steps, num_sensors), dtype=np.float32)
    t_array = np.arange(time_steps)
    
    base_background_rate = 0.02 # Lowered further to keep inactive nodes dark
    
    for i, s in enumerate(sensors):
        # 1. Normalize the sine wave so it strictly oscillates between 0.0 and 1.0
        normalized_wave = (np.sin((2 * np.pi * t_array / T) + s['phase']) + 1.0) / 2.0
        
        # 2. Apply Beta: 
        # If beta = 0.8, the peak multiplier is 0.8 * amp, and the baseline is very low (0.2 * 0.1 = 0.02).
        # This forces the nodes to completely "turn off" during their valleys.
        temporal_wave = s['amp'] * ((1.0 - beta) * 0.1 + beta * normalized_wave)
        
        lambda_graph[:, i] = base_background_rate + temporal_wave
        
    task_graph = np.random.poisson(lambda_graph).astype(np.int16)
    return task_graph, lambda_graph

def build_adjacency_matrix(sensors, threshold_distance):
    N = len(sensors)
    adj = np.zeros((N, N), dtype=np.float32)
    
    for i in range(N):
        for j in range(N):
            if i == j:
                adj[i, j] = 1.0 
            else:
                dist = np.sqrt((sensors[i]['x'] - sensors[j]['x'])**2 + (sensors[i]['y'] - sensors[j]['y'])**2)
                if dist <= threshold_distance:
                    adj[i, j] = 1.0 / (1.0 + dist)
                    
    return adj

def map_to_grid(task_graph, sensors, grid_size=config.GRID_SIZE):
    time_steps = task_graph.shape[0]
    X_dim, Y_dim = grid_size
    grid_tensor = np.zeros((time_steps, X_dim, Y_dim), dtype=np.int16)
    
    for i, s in enumerate(sensors):
        grid_tensor[:, s['x'], s['y']] += task_graph[:, i]
        
    return grid_tensor

if __name__ == "__main__":
    print(f"Generating network of {config.NUM_SENSORS} sensors across {config.NUM_CLUSTERS} clusters...")
    sensors = generate_sensor_network()
    
    print("Generating temporal task loads...")
    task_graph, rates_graph = generate_sensor_tasks(sensors)
    
    print("Building Adjacency Matrix for ST-GCN...")
    max_dim = max(config.GRID_SIZE)
    adj_matrix = build_adjacency_matrix(sensors, threshold_distance=max_dim * 0.1)
    
    print("Mapping back to 2D Grid for RL Environment...")
    task_grid = map_to_grid(task_graph, sensors)
    
    np.save("sensor_features.npy", task_graph) 
    np.save("sensor_adj.npy", adj_matrix)      
    np.save(config.DATA_SAVE_PATH, task_grid)  
    
    with open("sensor_metadata.json", "w") as f:
        json.dump(sensors, f)
        
    print("\n--- Generation Complete ---")
    print(f"ST-GCN Feature Matrix: {task_graph.shape}")
    print(f"ST-GCN Adjacency Matrix: {adj_matrix.shape}")
    print(f"RL Grid Observation: {task_grid.shape}")

    print("Exporting unified JSON for the HTML visualizer...")
    visualizer_data = {
        "grid_x": config.GRID_SIZE[0],
        "grid_y": config.GRID_SIZE[1],
        "time_steps": config.TIME_STEPS,
        "sensors": sensors,
        "graph": task_graph.tolist() 
    }
    
    with open("visualizer_data.json", "w") as f:
        json.dump(visualizer_data, f)
        
    print("Saved as visualizer_data.json")