import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _sparse_linear_combine(alpha, sp_a, sp_b):
    """
    Linearly combine two sparse tensors: alpha * sp_a + (1-alpha) * sp_b.
    Stays in sparse format to avoid N x N dense allocation.
    """
    # Coalesce both
    sp_a = sp_a.coalesce()
    sp_b = sp_b.coalesce()

    # Scale values
    vals_a = sp_a.values() * alpha
    vals_b = sp_b.values() * (1 - alpha)

    # Concatenate indices and values
    indices = torch.cat([sp_a.indices(), sp_b.indices()], dim=1)
    values = torch.cat([vals_a, vals_b])

    combined = torch.sparse_coo_tensor(indices, values, sp_a.shape)
    return combined.coalesce()


def _sparse_tensor_signature(sp_tensor):
    sp_tensor = sp_tensor.coalesce()
    return (
        tuple(sp_tensor.shape),
        int(sp_tensor._nnz()),
        str(sp_tensor.device),
        int(sp_tensor.indices().data_ptr()),
        int(sp_tensor.values().data_ptr()),
    )


class ContextAwareAttributePropagation(nn.Module):
    """
    Module 1: Context-aware Weighted Attribute Propagation.

    Combines three ideas:
    1. Topology-aware iterative propagation with observed-node clamping,
       based on TDAR's TAAP (Eq.7-8). Extends the basic Feature Propagation
       (Dirichlet energy minimization) with a global mean term to accelerate
       convergence for missing nodes.
    2. Learnable per-attribute importance weights via softplus. Inspired by
       LATAM's concept that different attributes have different importance.
       Note: LATAM applies weights inside random-walk transition probabilities;
       we apply them as post-propagation feature scaling, which is simpler but
       captures the same "attribute importance" intuition.
    3. Optional context co-occurrence weighting from random walks. Inspired by
       the idea in DeepWalk/Node2Vec of capturing high-order proximity via
       random walks. We construct an explicit co-occurrence matrix and blend
       it with the structural adjacency for propagation.
    """

    def __init__(self, num_features, num_iter=30, context_alpha=0.5):
        """
        Args:
            num_features: attribute dimension F
            num_iter: number of propagation iterations
            context_alpha: balance between structural and context adjacency
        """
        super().__init__()
        self.num_iter = num_iter
        self._X_propagated = None  # populated during forward()
        # Learnable attribute importance weights (inspired by LATAM's concept)
        self.attr_weights = nn.Parameter(torch.ones(num_features))
        # Learnable balance between structural adj and context weights
        # Initialized so that sigmoid(param) = context_alpha (default 0.5)
        self.context_alpha = nn.Parameter(torch.tensor(
            math.log(context_alpha / (1 - context_alpha))  # logit(context_alpha)
            if 0 < context_alpha < 1 else 0.0
        ))
        # Learnable weight for global mean injection (TDAR TAAP Eq.7)
        # Initialized so that sigmoid(param) = 0.1
        _gm_init = 0.1
        self.global_mean_weight = nn.Parameter(torch.tensor(
            math.log(_gm_init / (1 - _gm_init))  # logit(0.1) ≈ -2.197
        ))

        self._combined_adj_cache = None

    def _combine_with_cached_union(self, alpha, sp_a, sp_b):
        sp_a = sp_a.coalesce()
        sp_b = sp_b.coalesce()
        sig_a = _sparse_tensor_signature(sp_a)
        sig_b = _sparse_tensor_signature(sp_b)

        cache = self._combined_adj_cache
        if cache is None or cache['sig_a'] != sig_a or cache['sig_b'] != sig_b:
            cols = sp_a.size(1)
            idx_a = sp_a.indices()
            idx_b = sp_b.indices()
            val_a = sp_a.values()
            val_b = sp_b.values()

            flat_a = idx_a[0].to(torch.int64) * cols + idx_a[1].to(torch.int64)
            flat_b = idx_b[0].to(torch.int64) * cols + idx_b[1].to(torch.int64)
            flat_union = torch.unique(torch.cat([flat_a, flat_b]), sorted=True)

            pos_a = torch.searchsorted(flat_union, flat_a)
            pos_b = torch.searchsorted(flat_union, flat_b)

            union_val_a = torch.zeros(
                flat_union.numel(),
                dtype=val_a.dtype,
                device=val_a.device,
            )
            union_val_b = torch.zeros(
                flat_union.numel(),
                dtype=val_b.dtype,
                device=val_b.device,
            )
            union_val_a[pos_a] = val_a
            union_val_b[pos_b] = val_b

            union_indices = torch.stack([flat_union // cols, flat_union % cols])
            cache = {
                'sig_a': sig_a,
                'sig_b': sig_b,
                'shape': sp_a.shape,
                'indices': union_indices,
                'values_a': union_val_a,
                'values_b': union_val_b,
            }
            self._combined_adj_cache = cache

        values = alpha * cache['values_a'] + (1 - alpha) * cache['values_b']
        return torch.sparse_coo_tensor(
            cache['indices'],
            values,
            cache['shape'],
        ).coalesce()

    def forward(self, adj_prop, X_observed, observed_mask, context_weights=None):
        """
        Args:
            adj_prop: normalized propagation adjacency (N x N), sparse
            X_observed: feature matrix (N x F), zeros for missing nodes
            observed_mask: boolean mask (N,), True for observed nodes
            context_weights: optional co-occurrence weight matrix (N x N), sparse

        Returns:
            X_filled: complete feature matrix (N x F) with propagated attributes
        """
        # Step 1: Apply learnable attribute weights
        weights = F.softplus(self.attr_weights)

        # Step 2: Combine structural adjacency with context weights (sparse)
        if context_weights is not None:
            alpha = torch.sigmoid(self.context_alpha)
            adj_combined = self._combine_with_cached_union(
                alpha,
                adj_prop,
                context_weights,
            )
        else:
            adj_combined = adj_prop

        # Step 3: TDAR TAAP-style iterative propagation (Eq.7-8)
        # Extends basic FP with global mean acceleration
        out = X_observed.clone()

        # Compute global mean of observed attributes (TDAR Eq.7: X_bar_k)
        X_obs_only = X_observed[observed_mask]
        if X_obs_only.shape[0] > 0:
            global_mean = X_obs_only.mean(dim=0, keepdim=True)  # (1, F)
        else:
            global_mean = torch.zeros(1, X_observed.shape[1], device=X_observed.device)

        gm_alpha = torch.sigmoid(self.global_mean_weight)
        missing_mask = ~observed_mask
        observed_mask_2d = observed_mask.unsqueeze(1)

        for _ in range(self.num_iter):
            out = torch.spmm(adj_combined, out)
            if missing_mask.any():
                out = (1 - gm_alpha) * out + gm_alpha * global_mean
                out = torch.where(observed_mask_2d, X_observed, out)
            else:
                out = torch.where(observed_mask_2d, X_observed, out)

        # Save unweighted propagation result for attribute completion evaluation
        self._X_propagated = out.detach()

        # Step 4: Apply learnable attribute weights to the propagated result
        out = out * weights.unsqueeze(0)

        return out
