import torch
import torch.nn as nn
import config

class ConvLSTMCell(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size, bias=True):
        super(ConvLSTMCell, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.padding = kernel_size[0] // 2, kernel_size[1] // 2
        
        self.conv = nn.Conv2d(in_channels=self.input_dim + self.hidden_dim,
                              out_channels=4 * self.hidden_dim,
                              kernel_size=kernel_size, padding=self.padding, bias=bias)
        
        # Production upgrade: LayerNorm stabilizes deep temporal rollouts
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
        c_next = self.ln_c(c_next) # Apply norm
        
        h_next = o * torch.tanh(c_next)
        h_next = self.ln_h(h_next) # Apply norm
        
        return h_next, c_next

class ConvLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size, num_layers):
        super(ConvLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        cells = []
        for i in range(self.num_layers):
            cur_input_dim = input_dim if i == 0 else hidden_dim
            cells.append(ConvLSTMCell(input_dim=cur_input_dim,
                                      hidden_dim=self.hidden_dim,
                                      kernel_size=kernel_size))
        self.cell_list = nn.ModuleList(cells)
        self.final_conv = nn.Conv2d(hidden_dim, 1, kernel_size=1)

    def forward(self, x):
        b, seq_len, _, h, w = x.size()
        hidden_states = [(torch.zeros(b, self.hidden_dim, h, w).to(x.device),
                          torch.zeros(b, self.hidden_dim, h, w).to(x.device)) 
                         for _ in range(self.num_layers)]
        
        for t in range(seq_len):
            cur_input = x[:, t, :, :, :]
            for layer_idx, cell in enumerate(self.cell_list):
                h_next, c_next = cell(cur_input, hidden_states[layer_idx])
                hidden_states[layer_idx] = (h_next, c_next)
                cur_input = h_next 
                
        last_hidden = hidden_states[-1][0]
        prediction = self.final_conv(last_hidden)
        # ReLU ensures no negative task predictions
        return torch.relu(prediction)