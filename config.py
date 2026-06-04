import argparse


def parse_args():
    parser = argparse.ArgumentParser(description="HKAN-AMG")

    parser.add_argument("--dataset", type=str, default="ACM", choices=["ACM", "Wiki"])
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--missing_rate", type=float, default=0.5)

    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--emb_dim", type=int, default=128)
    parser.add_argument("--sphere_dim", type=int, default=64)
    parser.add_argument("--num_gcn_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.5)

    parser.add_argument("--kan_hidden", type=int, default=64)
    parser.add_argument("--kan_grid_size", type=int, default=8)
    parser.add_argument("--kan_spline_order", type=int, default=3)
    parser.add_argument("--struct_decoder_input", type=str, default="final",
                        choices=["final", "z_s_pre_ln"])
    parser.add_argument("--struct_score_mode", type=str, default="cosine",
                        choices=["cosine", "dot", "mixed"])

    parser.add_argument("--prop_num_iter", type=int, default=15)
    parser.add_argument("--prop_alpha", type=float, default=0.5)

    parser.add_argument("--use_context", action="store_true", default=True)
    parser.add_argument("--no_context", dest="use_context", action="store_false")
    parser.add_argument("--rw_num_walks", type=int, default=10)
    parser.add_argument("--rw_walk_length", type=int, default=40)
    parser.add_argument("--rw_window_size", type=int, default=5)
    parser.add_argument("--rw_p", type=float, default=1.0)
    parser.add_argument("--rw_q", type=float, default=1.0)
    parser.add_argument("--attr_k", type=int, default=10)

    parser.add_argument("--alpha_attr", type=float, default=1.0)
    parser.add_argument("--beta_vmf", type=float, default=0.005)
    parser.add_argument("--gamma_s_manifold", type=float, default=0.5)
    parser.add_argument("--delta_a_manifold", type=float, default=0.1)
    parser.add_argument("--eta_cross", type=float, default=0.5)
    parser.add_argument("--adaptive_loss", action="store_true", default=True)
    parser.add_argument("--no_adaptive_loss", dest="adaptive_loss", action="store_false")
    parser.add_argument("--vmf_warmup", type=int, default=50)

    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--patience", type=int, default=400)
    parser.add_argument("--eval_interval", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")

    parser.add_argument("--use_edge_sampling", action="store_true", default=False)
    parser.add_argument("--num_edge_samples", type=int, default=20000)

    parser.add_argument("--cluster_num_seeds", type=int, default=10)

    parser.add_argument("--preset", action="store_true", default=None)
    parser.add_argument("--no_preset", dest="preset", action="store_false")
    parser.add_argument("--save_dir", type=str, default="outputs")

    args = parser.parse_args()

    # This public release evaluates clustering on the final node representations.
    args.clustering_only = True

    if getattr(args, "preset", None) is None:
        args.preset = True
    if args.preset:
        _apply_dataset_preset(args, parser)
    _validate_args(args)
    return args


DATASET_PRESETS = {
    "ACM": {
        "dropout": 0.3,
        "struct_decoder_input": "z_s_pre_ln",
        "struct_score_mode": "dot",
    },
    "Wiki": {
        "dropout": 0.3,
        "struct_decoder_input": "z_s_pre_ln",
        "struct_score_mode": "dot",
        "use_edge_sampling": True,
        "num_edge_samples": 20000,
    },
}


def _apply_dataset_preset(args, parser):
    preset = DATASET_PRESETS.get(args.dataset)
    if not preset:
        return

    defaults = {a.dest: a.default for a in parser._actions}
    for key, value in preset.items():
        if getattr(args, key, None) == defaults.get(key):
            setattr(args, key, value)


def _validate_args(args):
    if not 0.0 <= float(args.missing_rate) <= 1.0:
        raise ValueError(f"--missing_rate must be in [0, 1], got {args.missing_rate}.")
    if int(args.epochs) <= 0:
        raise ValueError(f"--epochs must be > 0, got {args.epochs}.")
    if int(args.patience) < 0:
        raise ValueError(f"--patience must be >= 0, got {args.patience}.")
    if int(args.eval_interval) <= 0:
        raise ValueError(f"--eval_interval must be > 0, got {args.eval_interval}.")
    if int(args.attr_k) <= 0:
        raise ValueError(f"--attr_k must be > 0, got {args.attr_k}.")
    if int(args.num_edge_samples) <= 0:
        raise ValueError(f"--num_edge_samples must be > 0, got {args.num_edge_samples}.")
    if int(args.cluster_num_seeds) <= 0:
        raise ValueError(f"--cluster_num_seeds must be > 0, got {args.cluster_num_seeds}.")
