import numpy as np
import config
from inference_pipeline import ProactiveDecisionEngine

class MECSimulation:
    def __init__(self, task_tensor, decision_engine, num_uavs=3):
        self.task_tensor = task_tensor
        self.total_time_steps = task_tensor.shape[0]
        self.grid_x, self.grid_y = task_tensor.shape[1], task_tensor.shape[2]
        
        self.decision_engine = decision_engine
        self.window_size = config.WINDOW_SIZE
        
        self.num_uavs = num_uavs
        self.max_speed = config.MAX_UAV_SPEED
        self.coverage_radius = config.COVERAGE_RADIUS
        self.capacity = config.UAV_PROCESSING_CAPACITY
        
        self.uavs = []
        for i in range(self.num_uavs):
            self.uavs.append({
                'id': i,
                'pos': np.array([float(np.random.randint(0, self.grid_x)), 
                                 float(np.random.randint(0, self.grid_y))]),
                'battery': 100.0
            })
            
        # The true Latency tracking matrix (accumulates waiting tasks)
        self.task_queue = np.zeros((self.grid_x, self.grid_y))
        
        self.metrics = {
            'total_tasks_generated': 0,
            'total_tasks_processed': 0,
            'accumulated_latency_penalty': 0.0, # High penalty = High latency
            'energy_consumed': 0.0
        }

    def reset(self):
        self.current_step = self.window_size
        self.task_queue.fill(0)
        for uav in self.uavs:
            uav['battery'] = 100.0
            uav['pos'] = np.array([float(np.random.randint(0, self.grid_x)), 
                                   float(np.random.randint(0, self.grid_y))])
        self.metrics = {k: 0 for k in self.metrics}

    def step(self):
        if self.current_step >= self.total_time_steps:
            return True 
        
        past_window = self.task_tensor[self.current_step - self.window_size : self.current_step]
        new_tasks = self.task_tensor[self.current_step] 
        
        # 1. New tasks arrive in the queue
        self.task_queue += new_tasks
        self.metrics['total_tasks_generated'] += new_tasks.sum()
        
        # 2. Get AI Actions
        actions = self.decision_engine.get_actions(past_window, self.uavs)
        
        # 3. Move UAVs
        self._apply_physics(actions)
        
        # 4. Process Tasks (Reduce Queue)
        self._process_queue()
        
        # 5. Measure Latency (By Little's Law, remaining queue size = latency accumulation)
        self.metrics['accumulated_latency_penalty'] += self.task_queue.sum()
        
        self.current_step += 1
        return False 

    def _apply_physics(self, actions):
        for i, uav in enumerate(self.uavs):
            if uav['battery'] <= 0: continue
            
            movement = actions[i] * self.max_speed
            distance = np.linalg.norm(movement)
            
            energy_drain = distance * 0.2 + 0.1 # Drain for flight + hovering
            uav['battery'] = max(0.0, uav['battery'] - energy_drain)
            self.metrics['energy_consumed'] += energy_drain
            
            if uav['battery'] > 0:
                new_pos = uav['pos'] + movement
                # Strictly 0-indexed bounds check
                new_pos[0] = np.clip(new_pos[0], 0, self.grid_x - 1)
                new_pos[1] = np.clip(new_pos[1], 0, self.grid_y - 1)
                uav['pos'] = new_pos

    def _process_queue(self):
        """UAVs process tasks in the queue based on their capacity."""
        x_indices = np.arange(self.grid_x)
        y_indices = np.arange(self.grid_y)
        xx, yy = np.meshgrid(x_indices, y_indices, indexing='ij')
        
        for uav in self.uavs:
            if uav['battery'] <= 0: continue
            
            ux, uy = uav['pos']
            distance_squared = (xx - ux)**2 + (yy - uy)**2
            in_range = distance_squared <= (self.coverage_radius**2)
            
            # Find how many tasks are waiting in the covered area
            available_tasks = self.task_queue[in_range]
            total_available = available_tasks.sum()
            
            if total_available > 0:
                # UAV processes up to its capacity
                processed = min(total_available, self.capacity)
                self.metrics['total_tasks_processed'] += processed
                
                # Reduce the queue proportionally from covered cells
                reduction_ratio = processed / total_available
                self.task_queue[in_range] -= (available_tasks * reduction_ratio)

if __name__ == "__main__":
    try:
        tasks = np.load(config.DATA_SAVE_PATH)
    except FileNotFoundError:
        print("Run task_generation.py first.")
        exit()

    proactive_agent = ProactiveDecisionEngine(num_uavs=3)
    sim = MECSimulation(task_tensor=tasks, decision_engine=proactive_agent, num_uavs=3)
    sim.reset()

    print("Starting Physics & Latency Simulation...")
    done = False
    
    while not done:
        done = sim.step()
        if sim.current_step % 24 == 0:
            print(f"Time Step {sim.current_step}/{sim.total_time_steps} | "
                  f"Processed: {sim.metrics['total_tasks_processed']:,.0f} | "
                  f"Latency Penalty: {sim.metrics['accumulated_latency_penalty']:,.0f} | "
                  f"Avg Battery: {np.mean([u['battery'] for u in sim.uavs]):.1f}%")

    proc_rate = (sim.metrics['total_tasks_processed'] / sim.metrics['total_tasks_generated']) * 100
    print("\n--- Simulation Complete ---")
    print(f"Total Tasks Generated: {sim.metrics['total_tasks_generated']:,.0f}")
    print(f"Total Tasks Processed: {sim.metrics['total_tasks_processed']:,.0f} ({proc_rate:.2f}%)")
    print(f"Overall Latency Cost:  {sim.metrics['accumulated_latency_penalty']:,.0f}")