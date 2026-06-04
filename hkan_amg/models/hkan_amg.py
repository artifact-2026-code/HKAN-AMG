import torch
import torch.nn as nn
import torch.nn.functional as F

from .propagation import ContextAwareAttributePropagation
from .encoder import DecoupledGNNEncoder
from .hyperspherical import HypersphericalFusionModule
from .kan_decoder import StructureKANDecoder, AttributeKANDecoder


class HKANAMG(nn.Module):
    """
    HKAN-AMG: Hyperspherical KAN for Attribute-Missing Graphs.

    Full pipeline:
    Module 1: Context-aware Weighted Attribute Propagation
    Module 2: Decoupled GNN Encoder (structure + attribute branches)
    Module 3: Hyperspherical Mapping + Gated Fusion
    Module 4: KAN Dual Decoder (structure + attribute + cross-reconstruction)

    Cross-reconstruction: Each branch's embedding is used to reconstruct
    the other branch's target (z_s -> X_pred, z_a -> A_pred), encouraging
    information complementarity between structural and attribute semantics.
    """

    def __init__(self, num_features, hidden_dim=256, emb_dim=128,
                 sphere_dim=64, num_gcn_layers=2, dropout=0.5,
                 prop_num_iter=30, context_alpha=0.5, kan_hidden=32,
                 kan_grid_size=8, kan_spline_order=3,
                 struct_decoder_input='final', struct_score_mode='cosine'):
        super().__init__()
        self.struct_decoder_input = struct_decoder_input

        # Module 1: Attribute propagation
        self.propagation = ContextAwareAttributePropagation(
            num_features=num_features,
            num_iter=prop_num_iter,
            context_alpha=context_alpha,
        )

        # Module 2: Decoupled GNN encoder
        self.encoder = DecoupledGNNEncoder(
            input_dim=num_features,
            hidden_dim=hidden_dim,
            output_dim=emb_dim,
            num_layers=num_gcn_layers,
            dropout=dropout,
        )

        # Module 3: Hyperspherical mapping + gated fusion
        # sphere_dim <= 64 for numerical stability of vMF Bessel functions
        self.hyperspherical = HypersphericalFusionModule(
            input_dim=emb_dim,
            output_dim=sphere_dim,
        )

        # Module 4: KAN decoders
        # Main struct decoder input dim depends on struct_decoder_input
        struct_dec_dim = emb_dim if struct_decoder_input == 'z_s_pre_ln' else sphere_dim
        self.struct_decoder = StructureKANDecoder(
            input_dim=struct_dec_dim,
            hidden_dim=kan_hidden,
            grid_size=kan_grid_size,
            spline_order=kan_spline_order,
            score_mode=struct_score_mode,
        )
        self.attr_decoder = AttributeKANDecoder(
            input_dim=sphere_dim,
            output_dim=num_features,
            hidden_dim=kan_hidden * 4,
            grid_size=kan_grid_size,
            spline_order=kan_spline_order,
        )

        # Cross-reconstruction decoders for branch-level semantic consistency.
        # z_s -> X_pred (structure embedding should retain attribute info)
        # z_a -> A_pred (attribute embedding should retain structure info)
        self.struct_decoder_cross = StructureKANDecoder(
            input_dim=sphere_dim,
            hidden_dim=kan_hidden,
            grid_size=kan_grid_size,
            spline_order=kan_spline_order,
        )
        self.attr_decoder_cross = AttributeKANDecoder(
            input_dim=sphere_dim,
            output_dim=num_features,
            hidden_dim=kan_hidden * 4,
            grid_size=kan_grid_size,
            spline_order=kan_spline_order,
        )

    def forward(self, X_observed, observed_mask, adj_struct, adj_attr,
                adj_prop, edge_index, context_weights=None):
        """
        Args:
            X_observed: (N, F) feature matrix with zeros for missing nodes
            observed_mask: (N,) boolean mask, True for observed nodes
            adj_struct: normalized structural adjacency (sparse)
            adj_attr: normalized attribute similarity adjacency (sparse)
            adj_prop: normalized propagation matrix (sparse)
            edge_index: (2, E) sampled edges for structure loss
            context_weights: optional co-occurrence weight matrix (sparse)

        Returns:
            outputs: dict with all model outputs for loss computation
        """
        # Module 1: Fill missing attributes
        X_filled = self.propagation(adj_prop, X_observed, observed_mask, context_weights)

        # Module 2: Dual-branch encoding
        if self.struct_decoder_input == 'z_s_pre_ln':
            z_s, z_a, z_s_raw, z_a_raw = self.encoder(
                X_filled, adj_struct, adj_attr, return_pre_ln=True)
        else:
            z_s, z_a = self.encoder(X_filled, adj_struct, adj_attr)

        # Module 3: Hyperspherical mapping + fusion
        z_final, z_s_sphere, z_a_sphere, distributions = self.hyperspherical(z_s, z_a)

        # Module 4: Decoding
        struct_input = z_s_raw if self.struct_decoder_input == 'z_s_pre_ln' else z_final
        adj_logits = self.struct_decoder(struct_input, edge_index)
        x_pred = self.attr_decoder(z_final)

        # Cross-reconstruction
        x_pred_cross = self.attr_decoder_cross(z_s_sphere)
        adj_logits_cross = self.struct_decoder_cross(z_a_sphere, edge_index)

        return {
            'adj_logits': adj_logits,
            'x_pred': x_pred,
            'x_pred_cross': x_pred_cross,
            'adj_logits_cross': adj_logits_cross,
            'z_final': z_final,
            'z_s_sphere': z_s_sphere,
            'z_a_sphere': z_a_sphere,
            'enc_struct': z_s,
            'enc_attr': z_a,
            'distributions': distributions,
            'X_filled': X_filled,
        }

    @torch.no_grad()
    def get_final_representation(self, X_observed, observed_mask, adj_struct, adj_attr,
                                 adj_prop, context_weights=None):
        """
        Materialize the final node representations used for clustering.

        Returns:
            z_final: final node representations
            X_propagated: (N, F) propagated feature matrix for attr completion eval
        """
        was_training = self.training
        self.eval()
        X_filled = self.propagation(adj_prop, X_observed, observed_mask, context_weights)
        z_s, z_a = self.encoder(X_filled, adj_struct, adj_attr)
        z_final, _, _, _ = self.hyperspherical(z_s, z_a)
        # Return unweighted propagated features for fair attribute completion evaluation
        X_propagated = self.propagation._X_propagated
        if was_training:
            self.train()
        return z_final, X_propagated
