import torch
import torch.nn as nn
import torch.nn.functional as F

class FeatureExtractor(nn.Module):
    """Compresses the 100x100 heatmap down to a dense feature vector."""
    def __init__(self):
        super(FeatureExtractor, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=4, stride=2, padding=1) # 100x100 -> 50x50
        self.conv2 = nn.Conv2d(16, 32, kernel_size=4, stride=2, padding=1) # 50x50 -> 25x25
        self.conv3 = nn.Conv2d(32, 64, kernel_size=5, stride=5, padding=0) # 25x25 -> 5x5
        
        # Output spatial dim: 64 channels * 5 * 5 = 1600 features
        self.out_dim = 1600

    def forward(self, x):
        # x is expected to be [Batch, 1, Grid_X, Grid_Y]
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        return x.view(x.size(0), -1)

class ActorNetwork(nn.Module):
    def __init__(self, uav_feature_dim, action_dim):
        super(ActorNetwork, self).__init__()
        self.cnn = FeatureExtractor()
        # Input to linear: CNN output + UAV specific features
        self.fc1 = nn.Linear(self.cnn.out_dim + uav_feature_dim, 256)
        self.fc2 = nn.Linear(256, 128)
        self.action_out = nn.Linear(128, action_dim)

    def forward(self, heatmap, uav_features):
        cnn_features = self.cnn(heatmap)
        x = torch.cat([cnn_features, uav_features], dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return torch.tanh(self.action_out(x))

class CriticNetwork(nn.Module):
    def __init__(self, num_agents, uav_feature_dim, action_dim):
        super(CriticNetwork, self).__init__()
        self.cnn = FeatureExtractor()
        
        # Critic sees ONE global heatmap, plus ALL agent stats and ALL agent actions
        total_uav_features = uav_feature_dim * num_agents
        total_actions = action_dim * num_agents
        
        self.fc1 = nn.Linear(self.cnn.out_dim + total_uav_features + total_actions, 256)
        self.fc2 = nn.Linear(256, 128)
        self.q_out = nn.Linear(128, 1)

    def forward(self, global_heatmap, uav_states_all, action_all):
        cnn_features = self.cnn(global_heatmap)
        x = torch.cat([cnn_features, uav_states_all, action_all], dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.q_out(x)

class MADDPG_Agent:
    def __init__(self, num_agents, obs_dim, action_dim):
        self.num_agents = num_agents
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        
        # Dimensions for the centralized critic
        self.total_obs_dim = obs_dim * num_agents
        self.total_action_dim = action_dim * num_agents
        
        # Initialize Actors and Critics for each agent
        self.actors = [ActorNetwork(obs_dim, action_dim) for _ in range(num_agents)]
        self.target_actors = [ActorNetwork(obs_dim, action_dim) for _ in range(num_agents)]
        
        self.critics = [CriticNetwork(self.total_obs_dim, self.total_action_dim) for _ in range(num_agents)]
        self.target_critics = [CriticNetwork(self.total_obs_dim, self.total_action_dim) for _ in range(num_agents)]
        
        # Optimizers
        self.actor_optimizers = [torch.optim.Adam(actor.parameters(), lr=1e-4) for actor in self.actors]
        self.critic_optimizers = [torch.optim.Adam(critic.parameters(), lr=1e-3) for critic in self.critics]

    def update(self, memory_batch, agent_idx, gamma=0.99):
        """
        Updates the networks for a specific agent.
        memory_batch contains: (obs_all, actions_all, rewards, next_obs_all, dones)
        """
        obs_all, actions_all, rewards, next_obs_all, dones = memory_batch
        
        # 1. Update Critic
        with torch.no_grad():
            # Get next actions from target actors for all agents
            next_actions_all = []
            for i in range(self.num_agents):
                # Extract the specific agent's observation from the global observation tensor
                agent_next_obs = next_obs_all[:, i * self.obs_dim : (i + 1) * self.obs_dim]
                next_actions_all.append(self.target_actors[i](agent_next_obs))
            next_actions_all = torch.cat(next_actions_all, dim=1)
            
            # Centralized Target Q
            target_q = self.target_critics[agent_idx](next_obs_all, next_actions_all)
            # Reward isolation: Critic i only uses Reward i
            agent_reward = rewards[:, agent_idx].unsqueeze(1)
            agent_done = dones[:, agent_idx].unsqueeze(1)
            
            y = agent_reward + gamma * target_q * (1 - agent_done)
            
        current_q = self.critics[agent_idx](obs_all, actions_all)
        critic_loss = F.mse_loss(current_q, y)
        
        self.critic_optimizers[agent_idx].zero_grad()
        critic_loss.backward()
        self.critic_optimizers[agent_idx].step()
        
        # 2. Update Actor
        # The actor wants to maximize its Q-value according to the centralized critic
        curr_actions_all = actions_all.clone()
        # Replace the current agent's action with the one generated by the latest policy
        agent_obs = obs_all[:, agent_idx * self.obs_dim : (agent_idx + 1) * self.obs_dim]
        new_agent_action = self.actors[agent_idx](agent_obs)
        curr_actions_all[:, agent_idx * self.action_dim : (agent_idx + 1) * self.action_dim] = new_agent_action
        
        # Loss is the negative Q-value (since we want to maximize Q)
        actor_loss = -self.critics[agent_idx](obs_all, curr_actions_all).mean()
        
        self.actor_optimizers[agent_idx].zero_grad()
        actor_loss.backward()
        self.actor_optimizers[agent_idx].step()
        
        # Note: A soft-update step for target networks (tau) should be called after this.