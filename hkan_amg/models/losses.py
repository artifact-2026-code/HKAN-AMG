import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_soft_assignments(z, centroids, alpha=1.0):
    """
    Student-t soft assignments (DEC Eq. 1).
    q_ij = (1 + ||z_i - mu_j||^2 / alpha)^(-(alpha+1)/2) / sum_j'
    """
    dist_sq = torch.cdist(z, centroids, p=2).pow(2)
    q = (1.0 + dist_sq / alpha).pow(-(alpha + 1.0) / 2.0)
    q = q / q.sum(dim=1, keepdim=True)
    return q


def compute_target_distribution(q):
    """
    DEC target distribution P (Eq. 3).
    Sharpens Q by squaring and normalizing by cluster frequency.
    """
    f = q.sum(dim=0, keepdim=True)  # (1, K)
    p = (q ** 2) / f
    p = p / p.sum(dim=1, keepdim=True)
    return p.detach()


class HKANAMGLoss(nn.Module):
    """
    Module 5: Joint Loss for HKAN-AMG.

    Total loss combines 5 components via adaptive uncertainty weighting
    (Kendall et al., CVPR 2018). Each loss L_i is weighted by a learned
    precision 1/(2*sigma_i^2) with regularizer log(sigma_i), eliminating
    manual weight tuning. The dual-manifold losses (structure and attribute
    homophily) share a single learned weight (gamma=delta binding).

    Components and their sources:
    - L_str: structure reconstruction (weighted BCE, standard GAE practice)
    - L_attr: attribute reconstruction (balanced BCE for binary / MSE for continuous)
    - L_vMF: concentration regularization for both vMF branches (simplified from HKANLP)
    - L_s_manifold: softplus homophily loss on structural edges
      (TDAR NHS Eq.18 form, MANE manifold regularization concept)
    - L_a_manifold: softplus homophily loss on attribute-similarity edges
      (shares weight with L_s_manifold)
    - L_cross: dual-branch cross-reconstruction regularization
      (encourages semantic consistency between branches)

    When adaptive=False, falls back to fixed manual weights for ablation.
    """

    def __init__(self, alpha_attr=1.0, beta_vmf=0.005, gamma_s_manifold=0.1,
                 delta_a_manifold=0.1, eta_cross=0.5, is_binary=True,
                 adaptive=True, vmf_warmup=50, manifold_logvar_max=1.0,
                 dec_loss=False, dec_alpha=1.0, dec_init_weight=0.1):
        super().__init__()
        self.is_binary = is_binary
        self.adaptive = adaptive

        # vMF regularization uses fixed weight with warmup, not adaptive weighting.
        # It is a geometric constraint, not a log-likelihood, so Kendall's
        # homoscedastic uncertainty framework does not apply.
        self.beta_vmf = beta_vmf
        self.vmf_warmup = vmf_warmup
        self.manifold_logvar_max = manifold_logvar_max
        self._current_epoch = 0

        # DEC self-training state
        self.dec_loss_enabled = dec_loss
        self.dec_alpha = dec_alpha
        self._dec_centroids = None   # (K, D) set externally via refresh
        self._dec_target_p = None    # (N, K) set externally via refresh
        self._dec_active = False     # toggled by training loop after warmup

        if adaptive:
            # Learnable log-variance parameters (Kendall et al. 2018)
            # Effective weight = 1/(2*exp(log_var)).
            # We want initial effective weight = w, so log_var = -log(2*w).
            init_str = -math.log(2 * 1.0)                                    # w=1.0 → log_var≈-0.693
            init_attr = -math.log(2 * max(alpha_attr, 1e-6))                 # w=1.0 → log_var≈-0.693
            init_manifold = -math.log(2 * max(gamma_s_manifold, 1e-6))       # w=0.3 → log_var≈0.511
            init_cross = -math.log(2 * max(eta_cross, 1e-6))                 # w=0.5 → log_var≈0.0
            self.log_vars = nn.ParameterDict({
                'str': nn.Parameter(torch.tensor(init_str)),
                'attr': nn.Parameter(torch.tensor(init_attr)),
                'manifold': nn.Parameter(torch.tensor(init_manifold)),
                'cross': nn.Parameter(torch.tensor(init_cross)),
            })
            if dec_loss:
                init_dec = -math.log(2 * max(dec_init_weight, 1e-6))
                self.log_vars['dec'] = nn.Parameter(torch.tensor(init_dec))
        else:
            # Fixed weights fallback (for ablation)
            self.alpha = alpha_attr
            self.beta = beta_vmf
            self.gamma = gamma_s_manifold
            self.delta = delta_a_manifold
            self.eta = eta_cross

    def forward(self, outputs, targets):
        """
        Args:
            outputs: dict with model outputs
                - 'adj_logits': (E,) structure logits on sampled edges
                - 'x_pred': (N, F) attribute prediction
                - 'x_pred_cross': (N, F) cross-reconstruction of attributes from z_s
                - 'adj_logits_cross': (E,) cross-reconstruction of structure from z_a
                - 'distributions': dict with 'q_s', 'p_s', 'q_a', 'p_a'
                - 'z_s_sphere': (N, D) structure embedding on hypersphere
                - 'z_a_sphere': (N, D) attribute embedding on hypersphere
            targets: dict with ground truth
                - 'adj_labels': (E,) binary labels for sampled edges
                - 'edge_weight': (E,) pos_weight for BCE
                - 'x_original': (N, F) original features
                - 'missing_mask': (N,) boolean mask for missing nodes
                - 'adj_struct': sparse adjacency for manifold loss
                - 'adj_attr': sparse adjacency for manifold loss

        Returns:
            total_loss: scalar
            loss_dict: dict of individual loss values for logging
        """
        loss_dict = {}

        # L_str: structure reconstruction
        l_str = self._structure_loss(
            outputs['adj_logits'], targets['adj_labels'], targets.get('edge_weight')
        )
        loss_dict['l_str'] = l_str.item()

        # L_attr: attribute reconstruction
        l_attr = self._attribute_loss(
            outputs['x_pred'], targets['x_original'], targets.get('missing_mask')
        )
        loss_dict['l_attr'] = l_attr.item()

        # L_vMF: concentration regularization for both vMF distributions
        dists = outputs['distributions']
        l_vmf = self._vmf_kl_loss(dists['q_s'], dists['p_s']) + \
                self._vmf_kl_loss(dists['q_a'], dists['p_a'])
        loss_dict['l_vmf'] = l_vmf.item()

        # L_s_manifold: structure homophily
        l_s_manifold = self._manifold_loss(
            outputs['z_s_sphere'], targets['adj_struct']
        )
        loss_dict['l_s_manifold'] = l_s_manifold.item()

        # L_a_manifold: attribute homophily
        l_a_manifold = self._manifold_loss(
            outputs['z_a_sphere'], targets['adj_attr']
        )
        loss_dict['l_a_manifold'] = l_a_manifold.item()

        # L_cross: cross-reconstruction
        l_cross = torch.tensor(0.0, device=l_str.device)
        if 'x_pred_cross' in outputs and outputs['x_pred_cross'] is not None:
            l_cross_attr = self._attribute_loss(
                outputs['x_pred_cross'], targets['x_original'],
                targets.get('missing_mask')
            )
            l_cross = l_cross + l_cross_attr
        if 'adj_logits_cross' in outputs and outputs['adj_logits_cross'] is not None:
            l_cross_str = self._structure_loss(
                outputs['adj_logits_cross'], targets['adj_labels'],
                targets.get('edge_weight')
            )
            l_cross = l_cross + l_cross_str
        loss_dict['l_cross'] = l_cross.item()

        # L_dec: DEC self-training clustering loss
        l_dec = torch.tensor(0.0, device=l_str.device)
        if (self.dec_loss_enabled and self._dec_active
                and self._dec_centroids is not None
                and self._dec_target_p is not None):
            z_dec = outputs.get('z_dec')
            if z_dec is not None:
                q = compute_soft_assignments(z_dec, self._dec_centroids, self.dec_alpha)
                # KL(P || Q): P is fixed target, Q is current soft assignment
                l_dec = F.kl_div(q.clamp(min=1e-10).log(), self._dec_target_p,
                                 reduction='batchmean')
        loss_dict['l_dec'] = l_dec.item()

        # Total loss with adaptive or fixed weighting
        if self.adaptive:
            total = self._uncertainty_weight('str', l_str) \
                  + self._uncertainty_weight('attr', l_attr) \
                  + self._uncertainty_weight('manifold', l_s_manifold + l_a_manifold) \
                  + self._uncertainty_weight('cross', l_cross)

            # DEC: adaptive weight when active
            if self.dec_loss_enabled and self._dec_active and l_dec.item() > 0:
                total = total + self._uncertainty_weight('dec', l_dec)

            # vMF: fixed weight with linear warmup (geometric constraint, not likelihood)
            if self.vmf_warmup > 0 and self._current_epoch < self.vmf_warmup:
                vmf_weight = self.beta_vmf * (self._current_epoch / self.vmf_warmup)
            else:
                vmf_weight = self.beta_vmf
            total = total + vmf_weight * l_vmf
            loss_dict['w_vmf'] = vmf_weight

            # Log effective weights for monitoring
            for key in self.log_vars:
                lv = self.log_vars[key]
                eff_w = (1.0 / (2.0 * torch.exp(lv))).item()
                loss_dict[f'w_{key}'] = eff_w
        else:
            total = (l_str
                     + self.alpha * l_attr
                     + self.beta * l_vmf
                     + self.gamma * l_s_manifold
                     + self.delta * l_a_manifold
                     + self.eta * l_cross)

        loss_dict['total'] = total.item()

        return total, loss_dict

    def _structure_loss(self, logits, labels, edge_weight=None):
        """Weighted BCE loss for structure reconstruction."""
        if edge_weight is not None:
            # pos_weight scales inside the log for proper class-imbalance correction
            loss = F.binary_cross_entropy_with_logits(
                logits, labels, pos_weight=edge_weight
            )
        else:
            loss = F.binary_cross_entropy_with_logits(logits, labels)
        return loss

    def _attribute_loss(self, x_pred, x_original, missing_mask=None):
        """
        Attribute reconstruction loss.
        Bernoulli (balanced BCE) for binary, MSE for continuous.
        """
        if missing_mask is not None and missing_mask.any():
            # Focus on missing nodes
            pred = x_pred[missing_mask]
            true = x_original[missing_mask]
        else:
            # No missing nodes or mask not provided: evaluate on all nodes
            pred = x_pred
            true = x_original

        if pred.numel() == 0:
            return torch.tensor(0.0, device=x_pred.device)

        if self.is_binary:
            # Per-feature balanced BCE with log²-dampened pos_weight.
            # Raw pw = neg_count/pos_count can reach >1e8 on ultra-sparse
            # sparse binary features.
            # Pure log compresses too aggressively (median pw ≈ 6 vs global
            # scalar ≈ 78), losing the macro-semantic signal that benefits
            # clustering. log² dampening: pw = 1 + [log(raw_pw)]² preserves
            # per-feature ranking with moderate compression:
            #   raw_pw=1 → 1, raw_pw=100 → 22, raw_pw=1353 → 54
            # This sits between the global scalar's "sweet spot" and the
            # over-compressed log, balancing macro-semantics (clustering)
            # with micro-feature sensitivity (link prediction).
            pos_count = true.sum(dim=0)           # (F,)
            neg_count = true.shape[0] - pos_count  # (F,)
            pw_raw = (neg_count + 1e-5) / (pos_count + 1e-5)
            log_pw = torch.log(pw_raw.clamp(min=1.0))
            pw = (1.0 + log_pw ** 2).detach()
            loss = F.binary_cross_entropy_with_logits(
                pred, true, pos_weight=pw
            )
        else:
            loss = F.mse_loss(pred, true)

        return loss

    def _vmf_kl_loss(self, q_z, p_z):
        """
        Concentration regularization for vMF distributions.

        Penalizes kappa > 1 to prevent posterior collapse to a point mass
        on the hypersphere. This serves the same role as KL(vMF || Uniform)
        — keeping the distribution spread — but uses a simpler hinge penalty
        on kappa rather than the full KL expression (which requires numerically
        unstable Bessel function ratios in the gradient).

        Specifically: L = mean(max(kappa - 1, 0))
        """
        # Simple kappa regularization that achieves the same goal as KL:
        # prevent kappa from growing too large (keeps distributions spread)
        kappa = q_z.scale  # (N, 1)
        # kappa - 1 because we want kappa=1 (near-uniform) as the "prior" state
        kl_approx = (kappa - 1).squeeze(-1)
        kl_approx = kl_approx.clamp(min=0.0)  # only penalize kappa > 1
        return kl_approx.mean()

    def _uncertainty_weight(self, key, loss):
        """
        Adaptive uncertainty weighting (Kendall et al., CVPR 2018).
        L_weighted = loss / (2 * sigma^2) + log(sigma)
                   = loss / (2 * exp(log_var)) + log_var / 2

        Clamp ranges control the effective weight floor/ceiling:
        - 'str': [-4, 0] → weight in [0.5, ~27]
          Structure loss is easily fitted and needs a weight floor to prevent
          gradient starvation.
        - 'manifold': [-4, 1] → weight in [0.18, ~27]
          Initial gamma_s_manifold=0.3 maps to log_var≈0.51, so the upper
          clamp must be >= 0.51 for the configured default to take effect.
        - Other losses: [-4, 2] → weight in [0.07, ~27]
        """
        if key == 'str':
            log_var = self.log_vars[key].clamp(-4.0, 0.0)
        elif key == 'manifold':
            log_var = self.log_vars[key].clamp(-4.0, self.manifold_logvar_max)
        else:
            log_var = self.log_vars[key].clamp(-4.0, 2.0)
        return loss / (2 * torch.exp(log_var)) + log_var / 2

    def _manifold_loss(self, z, adj, max_edges=50000):
        """
        Homophily-preserving manifold loss on hypersphere.

        Inspired by TDAR's Node Homogeneity Score (NHS, Eq.18) and MANE's
        manifold regularization (Eq.3). Connected nodes should have similar
        embeddings on the hypersphere.

        Uses softplus form from TDAR NHS: L = mean(log(1 + exp(-cos_sim)))
        which has diminishing gradients for already-similar pairs (unlike
        the raw -cos_sim which has constant gradients).

        Note: On the unit hypersphere, maximizing cosine similarity is
        equivalent to minimizing squared Euclidean distance (MANE Eq.3),
        since ||z_i - z_j||^2 = 2 - 2*cos(z_i, z_j) when ||z||=1.

        Samples at most max_edges for efficiency on large graphs.
        """
        if adj.is_sparse:
            indices = adj.coalesce().indices()
        else:
            indices = adj.nonzero(as_tuple=False).t()

        # Remove self-loops: they always give cos_sim=1.0 (constant, zero gradient)
        non_self = indices[0] != indices[1]
        indices = indices[:, non_self]

        num_edges = indices.shape[1]
        if num_edges == 0:
            return torch.tensor(0.0, device=z.device)

        # Sample edges if too many (vary seed per epoch for coverage)
        if num_edges > max_edges:
            g = torch.Generator(device=indices.device).manual_seed(42 + self._current_epoch)
            perm = torch.randperm(num_edges, device=indices.device, generator=g)[:max_edges]
            indices = indices[:, perm]

        src, dst = indices[0], indices[1]
        z_norm = F.normalize(z, p=2, dim=1)
        cos_sim = (z_norm[src] * z_norm[dst]).sum(dim=1)

        # TDAR NHS-style softplus: log(1 + exp(-sim))
        # Gradient diminishes as similarity increases, focusing on dissimilar pairs
        loss = F.softplus(-cos_sim).mean()
        return loss
