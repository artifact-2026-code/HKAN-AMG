import torch
import torch.nn as nn
import torch.nn.functional as F


class BSplineBasis(nn.Module):
    """
    Compute B-spline basis functions for KAN layers.

    Implements the B-spline parameterization from the original KAN paper
    (Liu et al., 2024, "KAN: Kolmogorov-Arnold Networks").
    Given input x in [-1, 1], evaluates grid_size + spline_order basis functions
    using Cox-de Boor recursion.
    """

    def __init__(self, grid_size=8, spline_order=3):
        super().__init__()
        self.grid_size = grid_size
        self.spline_order = spline_order
        # Uniform knot vector on [-1, 1] with boundary padding
        knots = torch.linspace(-1, 1, grid_size + 1)
        # Extend knots for boundary conditions
        h = (knots[1] - knots[0]).item()
        pad_left = knots[0] - h * torch.arange(spline_order, 0, -1)
        pad_right = knots[-1] + h * torch.arange(1, spline_order + 1)
        self.register_buffer('knots', torch.cat([pad_left, knots, pad_right]))

    @property
    def num_bases(self):
        return self.grid_size + self.spline_order

    def forward(self, x):
        """
        Args:
            x: (*, ) input values, should be roughly in [-1, 1]

        Returns:
            bases: (*, num_bases) B-spline basis values
        """
        x = x.unsqueeze(-1)  # (*, 1)
        knots = self.knots  # (num_knots,)

        # Order-0 basis: indicator functions
        # Last interval uses <= to include right endpoint
        bases = ((x >= knots[:-1]) & (x < knots[1:])).float()  # (*, num_knots-1)
        # Fix right boundary: the last basis should include the right endpoint
        bases[..., -1] = torch.where(
            x.squeeze(-1) >= knots[-1],
            torch.ones_like(bases[..., -1]),
            bases[..., -1]
        )

        # Cox-de Boor recursion
        for k in range(1, self.spline_order + 1):
            left_num = x - knots[:-(k + 1)]
            left_den = knots[k:-1] - knots[:-(k + 1)]

            right_num = knots[k + 1:] - x
            right_den = knots[k + 1:] - knots[1:-k]

            # Avoid division by zero
            left = torch.where(left_den.abs() > 1e-8,
                               left_num / left_den, torch.zeros_like(left_num))
            right = torch.where(right_den.abs() > 1e-8,
                                right_num / right_den, torch.zeros_like(right_num))

            bases = left * bases[..., :-1] + right * bases[..., 1:]

        return bases  # (*, num_bases)


class KANLayer(nn.Module):
    """
    Kolmogorov-Arnold Network layer using B-spline basis functions.

    Each (input_dim, output_dim) pair has its own set of spline coefficients,
    realizing a learnable univariate function phi_{ij}(x_j).
    Output_i = sum_j phi_{ij}(x_j)
    """

    def __init__(self, in_features, out_features, grid_size=8, spline_order=3):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.basis = BSplineBasis(grid_size, spline_order)
        num_bases = self.basis.num_bases

        # Spline coefficients: (out_features, in_features, num_bases)
        self.coefficients = nn.Parameter(
            torch.empty(out_features, in_features, num_bases)
        )
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.reset_parameters()

    def reset_parameters(self):
        # Xavier init with correct fan: fan_in=in_features, fan_out=out_features
        # (num_bases are per-input nonlinear terms, not independent inputs)
        fan_in = self.in_features
        fan_out = self.out_features
        std = (2.0 / (fan_in + fan_out)) ** 0.5
        bound = std * (3.0 ** 0.5)  # uniform bound for xavier
        nn.init.uniform_(self.coefficients, -bound, bound)
        nn.init.zeros_(self.bias)

    def forward(self, x):
        """
        Args:
            x: (N, in_features)

        Returns:
            output: (N, out_features)
        """
        # Normalize input to [-1, 1] for stable B-spline evaluation
        # Using tanh to soft-clamp
        x_norm = torch.tanh(x)

        # Evaluate basis for each input dimension: (N, in_features, num_bases)
        bases = self.basis(x_norm)

        # Apply spline coefficients: sum over bases for each (out, in) pair
        # coefficients: (out, in, bases), bases: (N, in, bases)
        # output_i = sum_j sum_b coeff[i,j,b] * bases[n,j,b]
        # = einsum('oib, nib -> no')
        output = torch.einsum('oib, nib -> no', self.coefficients, bases)
        output = output + self.bias

        return output


class StructureKANDecoder(nn.Module):
    """
    Structure decoder: predicts adjacency from embeddings.

    Inspired by HKANLP's idea of replacing inner-product decoders with KAN to
    overcome the positive semi-definite limitation of ZZ^T. However, our design
    differs significantly from HKANLP's multi-polynomial bilinear decomposition
    (Eq.10: R(X) = sum_i phi_i(sum_s psi_is(x_s)) * (P_i Q_i^T + Q_i P_i^T)).
    We use a simplified edge-level scorer: cosine similarity -> KAN -> logit,
    which acts as a nonlinear edge scoring function. The B-spline KAN layer
    follows Liu et al. (2024) rather than HKANLP's simple two-layer MLP.

    Edge sampling strategy follows standard GAE practice (also used in AMER).
    """

    def __init__(self, input_dim, hidden_dim=32, grid_size=8, spline_order=3,
                 score_mode='cosine'):
        super().__init__()
        self.score_mode = score_mode
        # Input dimension depends on scoring mode
        if score_mode == 'mixed':
            feat_dim = 3  # [cosine_sim, log_norm_sum, abs(log_norm_diff)]
        else:
            feat_dim = 1  # cosine_sim or dot_product
        self.kan = nn.Sequential(
            KANLayer(feat_dim, hidden_dim, grid_size, spline_order),
            nn.SiLU(),
            KANLayer(hidden_dim, 1, grid_size, spline_order),
        )

    def forward(self, z, edge_index):
        """
        Args:
            z: (N, D) embeddings
            edge_index: (2, E) pairs of node indices to score

        Returns:
            logits: (E,) edge logits
        """
        src, dst = edge_index[0], edge_index[1]
        if self.score_mode == 'cosine':
            z_norm = F.normalize(z, p=2, dim=1)
            feat = (z_norm[src] * z_norm[dst]).sum(dim=1, keepdim=True)  # (E, 1)
        elif self.score_mode == 'dot':
            feat = (z[src] * z[dst]).sum(dim=1, keepdim=True)  # (E, 1)
        elif self.score_mode == 'mixed':
            z_norm = F.normalize(z, p=2, dim=1)
            cos_sim = (z_norm[src] * z_norm[dst]).sum(dim=1, keepdim=True)
            # Symmetric features: sum and abs-diff of log norms
            ln_src = z[src].norm(dim=1, keepdim=True).clamp(min=1e-8).log()
            ln_dst = z[dst].norm(dim=1, keepdim=True).clamp(min=1e-8).log()
            log_norm_sum = ln_src + ln_dst
            log_norm_absdiff = (ln_src - ln_dst).abs()
            feat = torch.cat([cos_sim, log_norm_sum, log_norm_absdiff], dim=1)  # (E, 3)
        logits = self.kan(feat).squeeze(-1)  # (E,)
        return logits

    def forward_full(self, z):
        """Full N x N adjacency reconstruction (for small graphs only).
        Only supports cosine mode."""
        if self.score_mode != 'cosine':
            raise NotImplementedError("forward_full only supports cosine score_mode")
        z_norm = F.normalize(z, p=2, dim=1)
        cos_sim = z_norm @ z_norm.t()  # (N, N)
        N = z.shape[0]
        cos_flat = cos_sim.reshape(-1, 1)  # (N*N, 1)
        logits_flat = self.kan(cos_flat).squeeze(-1)
        return logits_flat.reshape(N, N)


class AttributeKANDecoder(nn.Module):
    """
    Attribute decoder: reconstructs node features from embeddings.

    Uses B-spline KAN layers (Liu et al., 2024) to map z → X_pred.
    The B-spline learnable activation functions provide more flexible nonlinear
    mapping from hyperspherical embeddings to attribute space compared to MLP.
    """

    def __init__(self, input_dim, output_dim, hidden_dim=128,
                 grid_size=8, spline_order=3):
        super().__init__()
        self.decoder = nn.Sequential(
            KANLayer(input_dim, hidden_dim, grid_size, spline_order),
            nn.SiLU(),
            KANLayer(hidden_dim, output_dim, grid_size, spline_order),
        )

    def forward(self, z):
        """
        Args:
            z: (N, D) embeddings

        Returns:
            X_pred: (N, F) predicted features
        """
        return self.decoder(z)
