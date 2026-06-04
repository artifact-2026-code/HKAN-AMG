import torch
import torch.nn as nn
import torch.nn.functional as F


class GCNLayer(nn.Module):
    """Standard GCN layer: output = A_norm @ (X @ W) + b."""

    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x, adj):
        support = torch.mm(x, self.weight)
        if adj.is_sparse:
            output = torch.spmm(adj, support)
        else:
            output = torch.mm(adj, support)
        if self.bias is not None:
            output = output + self.bias
        return output


class DecoupledBranch(nn.Module):
    """
    Single branch of the decoupled encoder.
    Uses shared W_c (passed in) and its own exclusive W_e.
    """

    def __init__(self, input_dim, shared_dim, exclusive_dim, output_dim,
                 num_layers=2, dropout=0.5):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = nn.Dropout(dropout)

        # First layer: exclusive part (shared W_c is external)
        self.W_e_first = nn.Linear(input_dim, exclusive_dim, bias=False)
        self.bias_first = nn.Parameter(torch.zeros(shared_dim + exclusive_dim))

        # Subsequent GCN layers (note: the first aggregation happens in forward()
        # via spmm, so num_layers=2 means 2 total aggregations: spmm + 1 GCNLayer)
        self.gcn_layers = nn.ModuleList()
        hidden_dim = shared_dim + exclusive_dim
        for i in range(1, num_layers):
            out_dim = output_dim if i == num_layers - 1 else hidden_dim
            self.gcn_layers.append(GCNLayer(hidden_dim, out_dim))
        # If num_layers==1, gcn_layers is empty; we still need output projection
        if num_layers == 1:
            self.output_proj = nn.Linear(hidden_dim, output_dim)
        else:
            self.output_proj = None

    def forward(self, x, adj, shared_transform):
        """
        Args:
            x: input features (N x input_dim)
            adj: adjacency matrix (N x N), sparse
            shared_transform: W_c(x) result (N x shared_dim)
        """
        # First layer: [W_c(x); W_e(x)] + bias
        h_exclusive = self.W_e_first(x)
        h = torch.cat([shared_transform, h_exclusive], dim=1) + self.bias_first

        # GCN aggregation
        if adj.is_sparse:
            h = torch.spmm(adj, h)
        else:
            h = torch.mm(adj, h)
        h = F.relu(h)
        h = self.dropout(h)

        # Subsequent layers
        if len(self.gcn_layers) > 0:
            for layer in self.gcn_layers:
                h = layer(h, adj)
                if layer != self.gcn_layers[-1]:
                    h = F.relu(h)
                    h = self.dropout(h)
        elif self.output_proj is not None:
            # num_layers==1: single aggregation already done, just project
            h = self.output_proj(h)

        return h


class DecoupledGNNEncoder(nn.Module):
    """
    Module 2: Decoupled GNN Encoder.

    Two parallel GCN branches with shared/exclusive weight decomposition,
    inspired by DCNE (Wang et al., IEEE TKDE 2023):
    - Shared W_c captures common semantics across branches
    - Exclusive W_e per branch captures branch-specific information

    Key differences from DCNE:
    1. We use GCN aggregation instead of DCNE's GAT attention mechanism,
       trading expressiveness for efficiency.
    2. Shared W_c is only applied at the first layer; subsequent layers
       use independent parameters per branch.
    3. The attribute branch operates on a kNN cosine-similarity graph
       (similar to AM-GCN), NOT DCNE's node-attribute bipartite graph
       with bidirectional message passing. We adopt the higher-level idea
       of building a separate attribute-similarity graph but use a simpler
       node-node similarity graph construction.
    """

    def __init__(self, input_dim, hidden_dim, output_dim,
                 num_layers=2, dropout=0.5):
        """
        Args:
            input_dim: input feature dimension F
            hidden_dim: hidden dimension (split into shared + exclusive)
            output_dim: output embedding dimension
            num_layers: number of GCN layers per branch
            dropout: dropout rate
        """
        super().__init__()
        shared_dim = hidden_dim // 2
        exclusive_dim = hidden_dim - shared_dim

        # Shared weight W_c (used by BOTH branches)
        self.W_c = nn.Linear(input_dim, shared_dim, bias=False)
        nn.init.xavier_uniform_(self.W_c.weight)

        # Structure branch
        self.struct_branch = DecoupledBranch(
            input_dim, shared_dim, exclusive_dim, output_dim, num_layers, dropout
        )

        # Attribute branch
        self.attr_branch = DecoupledBranch(
            input_dim, shared_dim, exclusive_dim, output_dim, num_layers, dropout
        )

        # LayerNorm to stabilize encoder output scale before vMF mapping
        self.norm_s = nn.LayerNorm(output_dim)
        self.norm_a = nn.LayerNorm(output_dim)

    def forward(self, X_filled, adj_struct, adj_attr, return_pre_ln=False):
        """
        Args:
            X_filled: complete feature matrix from Module 1 (N x F)
            adj_struct: normalized structural adjacency (N x N)
            adj_attr: normalized attribute similarity adjacency (N x N)
            return_pre_ln: if True, also return pre-LayerNorm outputs

        Returns:
            z_s: structure embedding (N x output_dim)
            z_a: attribute embedding (N x output_dim)
            z_s_raw, z_a_raw: (only if return_pre_ln) pre-LayerNorm outputs
        """
        # Shared transformation (same W_c for both branches)
        h_shared = self.W_c(X_filled)

        z_s_raw = self.struct_branch(X_filled, adj_struct, h_shared)
        z_a_raw = self.attr_branch(X_filled, adj_attr, h_shared)

        z_s = self.norm_s(z_s_raw)
        z_a = self.norm_a(z_a_raw)

        if return_pre_ln:
            return z_s, z_a, z_s_raw, z_a_raw
        return z_s, z_a
