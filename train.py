"""
HKAN-AMG clustering example.

Usage:
  python train.py --dataset ACM --seed 42 --save_dir outputs/ACM_seed_42
"""

import os
import random

import numpy as np
import scipy.sparse as sp
import torch

from config import parse_args
from hkan_amg.models import HKANAMG, HKANAMGLoss
from hkan_amg.utils.data_loader import load_dataset, mask_attributes
from hkan_amg.utils.evaluation import evaluate_clustering, format_clustering_metrics
from hkan_amg.utils.preprocessing import (
    compute_attribute_similarity_graph,
    get_propagation_matrix,
    normalize_adjacency,
)
from hkan_amg.utils.random_walk import compute_cooccurrence_weights


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_device_sparse(tensor, device):
    return tensor.coalesce().to(device)


def undirected_edges(adj):
    coo = sp.coo_matrix(adj)
    mask = coo.row < coo.col
    return np.column_stack([coo.row[mask], coo.col[mask]]).astype(np.int64)


def sample_edges(adj, num_samples, seed):
    rng = np.random.RandomState(seed)
    pos = undirected_edges(adj)
    if len(pos) == 0:
        raise ValueError("The graph has no edges.")

    if num_samples and num_samples > 0:
        num_pos = min(len(pos), max(1, num_samples // 2))
        pos = pos[rng.choice(len(pos), size=num_pos, replace=False)]

    num_nodes = adj.shape[0]
    adj_coo = sp.coo_matrix(adj)
    edge_set = set(zip(adj_coo.row.tolist(), adj_coo.col.tolist()))
    neg = []
    neg_seen = set()
    while len(neg) < len(pos):
        src = int(rng.randint(0, num_nodes))
        dst = int(rng.randint(0, num_nodes))
        if src == dst:
            continue
        if (src, dst) in edge_set or (dst, src) in edge_set:
            continue
        if (src, dst) in neg_seen or (dst, src) in neg_seen:
            continue
        neg_seen.add((src, dst))
        neg_seen.add((dst, src))
        neg.append([src, dst])

    neg = np.asarray(neg, dtype=np.int64)
    pairs = np.vstack([pos, neg])
    labels = np.concatenate([
        np.ones(len(pos), dtype=np.float32),
        np.zeros(len(neg), dtype=np.float32),
    ])
    order = rng.permutation(len(labels))
    return pairs[order], labels[order]


def build_context(args, adj):
    if not args.use_context:
        return None
    return compute_cooccurrence_weights(
        adj,
        args.rw_num_walks,
        args.rw_walk_length,
        args.rw_window_size,
        args.rw_p,
        args.rw_q,
    )


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")

    os.makedirs(args.save_dir, exist_ok=True)

    adj, features, labels, is_binary = load_dataset(args.dataset, args.data_dir)
    observed_idx, missing_idx, x_observed, x_original, observed_mask = mask_attributes(
        features,
        args.missing_rate,
        seed=args.seed,
    )

    adj_struct = to_device_sparse(normalize_adjacency(adj), device)
    adj_prop = to_device_sparse(get_propagation_matrix(adj), device)
    adj_attr = to_device_sparse(
        compute_attribute_similarity_graph(x_observed, observed_idx, k=args.attr_k),
        device,
    )
    context_weights = build_context(args, adj)
    if context_weights is not None:
        context_weights = to_device_sparse(context_weights, device)

    x_observed = x_observed.to(device)
    x_original = x_original.to(device)
    observed_mask = observed_mask.to(device)
    missing_mask = torch.zeros(features.shape[0], dtype=torch.bool, device=device)
    missing_mask[missing_idx.to(device)] = True

    model = HKANAMG(
        num_features=features.shape[1],
        hidden_dim=args.hidden_dim,
        emb_dim=args.emb_dim,
        sphere_dim=args.sphere_dim,
        num_gcn_layers=args.num_gcn_layers,
        dropout=args.dropout,
        prop_num_iter=args.prop_num_iter,
        context_alpha=args.prop_alpha,
        kan_hidden=args.kan_hidden,
        kan_grid_size=args.kan_grid_size,
        kan_spline_order=args.kan_spline_order,
        struct_decoder_input=args.struct_decoder_input,
        struct_score_mode=args.struct_score_mode,
    ).to(device)

    criterion = HKANAMGLoss(
        alpha_attr=args.alpha_attr,
        beta_vmf=args.beta_vmf,
        gamma_s_manifold=args.gamma_s_manifold,
        delta_a_manifold=args.delta_a_manifold,
        eta_cross=args.eta_cross,
        is_binary=is_binary,
        adaptive=args.adaptive_loss,
        vmf_warmup=args.vmf_warmup,
        dec_loss=False,
    ).to(device)

    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(criterion.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    best_nmi = -1.0
    best_metrics = None
    best_epoch = 0
    patience_left = args.patience

    for epoch in range(1, args.epochs + 1):
        model.train()
        criterion._current_epoch = epoch

        edge_pairs, edge_labels = sample_edges(
            adj,
            args.num_edge_samples if args.use_edge_sampling else 0,
            seed=args.seed + epoch,
        )
        edge_index = torch.from_numpy(edge_pairs.T).long().to(device)
        edge_labels = torch.from_numpy(edge_labels).float().to(device)

        optimizer.zero_grad()
        outputs = model(
            x_observed,
            observed_mask,
            adj_struct,
            adj_attr,
            adj_prop,
            edge_index,
            context_weights=context_weights,
        )
        loss, loss_dict = criterion(outputs, {
            "adj_labels": edge_labels,
            "x_original": x_original,
            "missing_mask": missing_mask,
            "adj_struct": adj_struct,
            "adj_attr": adj_attr,
        })
        loss.backward()
        optimizer.step()

        if epoch % args.eval_interval == 0 or epoch == args.epochs:
            model.eval()
            with torch.no_grad():
                final_repr, _ = model.get_final_representation(
                    x_observed,
                    observed_mask,
                    adj_struct,
                    adj_attr,
                    adj_prop,
                    context_weights=context_weights,
                )
            metrics = evaluate_clustering(
                final_repr.cpu().numpy(),
                labels.cpu().numpy(),
                num_seeds=args.cluster_num_seeds,
            )
            print(
                f"Epoch {epoch:04d} "
                f"loss={loss_dict['total']:.4f} "
                f"{format_clustering_metrics(metrics)}"
            )

            if metrics["nmi"] > best_nmi:
                best_nmi = metrics["nmi"]
                best_metrics = metrics
                best_epoch = epoch
                patience_left = args.patience
                torch.save(model.state_dict(), os.path.join(args.save_dir, "best_model.pt"))
            else:
                patience_left -= args.eval_interval
                if patience_left <= 0:
                    break

    result_path = os.path.join(args.save_dir, "results.txt")
    with open(result_path, "w", encoding="utf-8") as f:
        f.write(f"Dataset: {args.dataset}\n")
        f.write(f"Seed: {args.seed}\n")
        f.write(f"Missing rate: {args.missing_rate}\n")
        f.write(f"Best epoch: {best_epoch}\n")
        f.write(f"Final node representations: {format_clustering_metrics(best_metrics)}\n")

    print(f"Best epoch: {best_epoch}")
    print(format_clustering_metrics(best_metrics))
    print(f"Results saved to {result_path}")


if __name__ == "__main__":
    main()
