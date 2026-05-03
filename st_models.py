import torch
import torch.nn as nn
import torch.nn.functional as F
import config

# ==========================================
# 1. GRAPH PROCESSING (ST-GCN)
# ==========================================
class GraphConv(nn.Module):
    def __init__(self, in_features, out_features):
        super(GraphConv, self).__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x, adj):
        # x: (Batch, Seq, Nodes, Features)
        support = torch.matmul(x, self.weight) 
        output = torch.einsum("ij,btjf->btif", adj, support)
        return output

class STGCN_Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(STGCN_Block, self).__init__()
        self.spatial_gcn = GraphConv(in_channels, out_channels)
        self.temporal_conv = nn.Conv2d(in_channels=out_channels, 
                                       out_channels=out_channels, 
                                       kernel_size=(3, 1), 
                                       padding=(1, 0))
        self.norm = nn.LayerNorm(out_channels)

    def forward(self, x, adj):
        b, seq, n, c = x.size()
        
        # Spatial Graph Convolution
        x_gcn = F.relu(self.spatial_gcn(x, adj))
        
        # Temporal Convolution (Permute to Batch, Channels, Seq, Nodes)
        x_tcn = x_gcn.permute(0, 3, 1, 2)
        x_tcn = F.relu(self.temporal_conv(x_tcn))
        
        # Permute back and normalize
        out = x_tcn.permute(0, 2, 3, 1)
        out = self.norm(out)
        return out

# ==========================================
# 2. GRID PROCESSING (ConvLSTM)
# ==========================================
class ConvLSTMCell(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size):
        super(ConvLSTMCell, self).__init__()
        self.hidden_dim = hidden_dim
        padding = kernel_size[0] // 2, kernel_size[1] // 2
        
        self.conv = nn.Conv2d(in_channels=input_dim + hidden_dim,
                              out_channels=4 * hidden_dim,
                              kernel_size=kernel_size, padding=padding)
        
        # Layer normalization for stability across large spatial grids
        self.ln_c = nn.LayerNorm([hidden_dim, config.GRID_SIZE[0], config.GRID_SIZE[1]])
        self.ln_h = nn.LayerNorm([hidden_dim, config.GRID_SIZE[0], config.GRID_SIZE[1]])

    def forward(self, input_tensor, cur_state):
        h_cur, c_cur = cur_state
        combined = torch.cat([input_tensor, h_cur], dim=1) 
        combined_conv = self.conv(combined)
        
        cc_i, cc_f, cc_o, cc_g = torch.split(combined_conv, self.hidden_dim, dim=1)
        
        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)
        
        c_next = f * c_cur + i * g
        c_next = self.ln_c(c_next)
        
        h_next = o * torch.tanh(c_next)
        h_next = self.ln_h(h_next)
        
        return h_next, c_next

# ==========================================
# 3. HYBRID PIPELINE
# ==========================================
class HybridSTPredictor(nn.Module):
    def __init__(self, num_nodes, sensor_coords):
        super(HybridSTPredictor, self).__init__()
        self.grid_x, self.grid_y = config.GRID_SIZE
        self.num_nodes = num_nodes
        
        # Pre-compute mapping matrix to project Graph to Grid differentiably
        # Shape: (Nodes, Grid_X * Grid_Y)
        self.mapping_matrix = self._build_mapping_matrix(sensor_coords).to(config.DEVICE)
        
        # 1. ST-GCN Layers
        self.stgcn1 = STGCN_Block(in_channels=1, out_channels=16)
        self.stgcn2 = STGCN_Block(in_channels=16, out_channels=config.STGCN_CHANNELS)
        
        # 2. ConvLSTM Layers (Processes the projected grid)
        self.convlstm_cells = nn.ModuleList([
            ConvLSTMCell(input_dim=config.STGCN_CHANNELS, hidden_dim=config.CONVLSTM_CHANNELS, kernel_size=(3, 3)),
            ConvLSTMCell(input_dim=config.CONVLSTM_CHANNELS, hidden_dim=config.CONVLSTM_CHANNELS, kernel_size=(3, 3))
        ])
        
        # 3. Spatial smoothing and final output mapping
        self.decoder_conv = nn.Sequential(
            nn.Conv2d(config.CONVLSTM_CHANNELS, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 1, kernel_size=1)
        )

    def _build_mapping_matrix(self, sensors):
        """Creates a sparse mapping to instantly project N nodes onto the HxW grid."""
        mapping = torch.zeros((self.num_nodes, self.grid_x * self.grid_y))
        for i, s in enumerate(sensors):
            # 1D flattened index
            flat_idx = s['x'] * self.grid_y + s['y']
            mapping[i, flat_idx] = 1.0
        return mapping

    def forward(self, x_graph, adj):
        """
        x_graph: (Batch, Seq_len, Nodes, 1) - Historical task loads at sensors
        adj: (Nodes, Nodes) - Adjacency matrix
        """
        b, seq, n, _ = x_graph.size()
        
        # 1. Graph Processing
        feat_graph = self.stgcn1(x_graph, adj)
        feat_graph = self.stgcn2(feat_graph, adj) # Shape: (Batch, Seq, Nodes, STGCN_CHANNELS)
        
        # 2. Project Graph to Grid
        # Multiply nodes by mapping matrix to scatter them onto flattened grid
        # Output shape: (Batch, Seq, STGCN_CHANNELS, Grid_X * Grid_Y)
        grid_flat = torch.matmul(feat_graph.permute(0, 1, 3, 2), self.mapping_matrix)
        
        # Reshape to 2D Spatial Grid
        # Shape: (Batch, Seq, STGCN_CHANNELS, Grid_X, Grid_Y)
        grid_spatial = grid_flat.view(b, seq, config.STGCN_CHANNELS, self.grid_x, self.grid_y)
        
        # 3. Grid Processing via ConvLSTM
        h, w = self.grid_x, self.grid_y
        hidden_states = [(torch.zeros(b, config.CONVLSTM_CHANNELS, h, w).to(x_graph.device),
                          torch.zeros(b, config.CONVLSTM_CHANNELS, h, w).to(x_graph.device)) 
                         for _ in range(len(self.convlstm_cells))]
                         
        for t in range(seq):
            cur_input = grid_spatial[:, t, :, :, :]
            for layer_idx, cell in enumerate(self.convlstm_cells):
                h_next, c_next = cell(cur_input, hidden_states[layer_idx])
                hidden_states[layer_idx] = (h_next, c_next)
                cur_input = h_next
                
        # Take the final hidden state of the sequence
        last_hidden = hidden_states[-1][0]
        
        # 4. Decode to task forecast
        prediction = self.decoder_conv(last_hidden)
        
        return F.relu(prediction) # Shape: (Batch, 1, Grid_X, Grid_Y)