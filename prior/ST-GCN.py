import torch
import torch.nn as nn
import torch.nn.functional as F

class GraphConv(nn.Module):
    """Basic Spatial Graph Convolution Layer"""
    def __init__(self, in_features, out_features):
        super(GraphConv, self).__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x, adj):
        # x: (Batch, Seq_len, Nodes, Features)
        # adj: Normalized Adjacency Matrix (Nodes, Nodes)
        
        # Multiply features by weights
        support = torch.matmul(x, self.weight) 
        # Aggregate neighborhood information
        output = torch.matmul(adj, support) 
        return output

class STGCN_Block(nn.Module):
    """Spatio-Temporal Graph Convolutional Block"""
    def __init__(self, in_channels, spatial_channels, out_channels, num_nodes):
        super(STGCN_Block, self).__init__()
        
        self.spatial_gcn = GraphConv(in_channels, spatial_channels)
        
        # Temporal Convolution (1D Conv applied over the sequence dimension)
        self.temporal_conv = nn.Conv2d(in_channels=spatial_channels, 
                                       out_channels=out_channels, 
                                       kernel_size=(3, 1), # Kernel size 3 over time, 1 over nodes
                                       padding=(1, 0))
        self.relu = nn.ReLU()

    def forward(self, x, adj):
        # x shape: (Batch, Channels, Seq_len, Nodes)
        b, c, t, n = x.size()
        
        # Reshape for GCN: (Batch, Seq_len, Nodes, Channels)
        x_gcn = x.permute(0, 2, 3, 1)
        x_gcn = self.relu(self.spatial_gcn(x_gcn, adj))
        
        # Reshape for Temporal Conv: (Batch, Channels, Seq_len, Nodes)
        x_tcn = x_gcn.permute(0, 3, 1, 2)
        x_tcn = self.relu(self.temporal_conv(x_tcn))
        
        return x_tcn

class STGCN_Predictor(nn.Module):
    def __init__(self, num_nodes, in_channels, seq_len):
        super(STGCN_Predictor, self).__init__()
        
        # Stacked ST-GCN blocks
        self.block1 = STGCN_Block(in_channels, 16, 32, num_nodes)
        self.block2 = STGCN_Block(32, 32, 64, num_nodes)
        
        # Fully connected layer to output next-step prediction
        self.fc = nn.Linear(64 * seq_len, 1)

    def forward(self, x, adj):
        # x: (Batch, Channels, Seq_len, Nodes)
        x = self.block1(x, adj)
        x = self.block2(x, adj)
        
        # Flatten temporal and channel dimensions for final prediction
        b, c, t, n = x.size()
        x = x.permute(0, 3, 1, 2).reshape(b, n, -1) # (Batch, Nodes, Channels * Seq_len)
        
        out = self.fc(x) # Output shape: (Batch, Nodes, 1)
        return out.squeeze(-1)