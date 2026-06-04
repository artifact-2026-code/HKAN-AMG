import os

import numpy as np
import scipy.sparse as sp
import torch
from torch_geometric.datasets import AttributedGraphDataset


def load_dataset(name, data_dir):
    """
    Load ACM or Wiki into a unified format.

    Returns:
        adj: scipy.sparse.csr_matrix (N x N)
        features: torch.FloatTensor (N x F), dense
        labels: torch.LongTensor (N,)
        is_binary: bool, whether features are binary
    """
    if name == "ACM":
        npz_path = os.path.join(data_dir, "ACM", "processed.npz")
        if not os.path.exists(npz_path):
            raise FileNotFoundError(f"ACM processed data not found at {npz_path}.")
        data = np.load(npz_path, allow_pickle=True)
        adj = sp.csr_matrix(
            (data["adj_data"], (data["adj_row"], data["adj_col"])),
            shape=tuple(data["adj_shape"]),
        )
        features = torch.FloatTensor(data["features"])
        labels = torch.LongTensor(data["labels"])
        is_binary = True

    elif name == "Wiki":
        dataset = AttributedGraphDataset(root=data_dir, name="Wiki")
        data = dataset[0]
        adj = _edge_index_to_sparse(data.edge_index, data.num_nodes)
        features = data.x
        if features.is_sparse:
            features = features.to_dense()
        labels = data.y
        if labels.dim() > 1:
            labels = labels.argmax(dim=1)
        is_binary = False

    else:
        raise ValueError(f"Unsupported dataset in this release: {name}")

    features = features.float()
    labels = labels.long()

    adj = adj + adj.T
    adj[adj > 1] = 1
    adj.setdiag(0)
    adj.eliminate_zeros()

    return adj, features, labels, is_binary


def _edge_index_to_sparse(edge_index, num_nodes):
    row = edge_index[0].cpu().numpy()
    col = edge_index[1].cpu().numpy()
    data = np.ones(len(row), dtype=np.float32)
    return sp.csr_matrix((data, (row, col)), shape=(num_nodes, num_nodes))


def mask_attributes(features, missing_rate, seed=42):
    """
    Randomly mask whole node attributes.
    """
    if not 0.0 <= float(missing_rate) <= 1.0:
        raise ValueError(f"missing_rate must be in [0, 1], got {missing_rate}.")

    rng = np.random.RandomState(seed)
    num_nodes = features.shape[0]
    num_missing = int(num_nodes * missing_rate)
    if float(missing_rate) > 0.0 and num_missing == 0:
        raise ValueError(
            f"missing_rate={missing_rate} masks zero nodes for a graph with {num_nodes} nodes."
        )
    if num_missing >= num_nodes:
        raise ValueError(
            f"missing_rate={missing_rate} masks all nodes for a graph with {num_nodes} nodes."
        )

    all_indices = rng.permutation(num_nodes)
    missing_indices = torch.LongTensor(np.sort(all_indices[:num_missing]))
    observed_indices = torch.LongTensor(np.sort(all_indices[num_missing:]))

    X_original = features.clone()
    X_observed = features.clone()
    X_observed[missing_indices] = 0.0

    observed_mask = torch.zeros(num_nodes, dtype=torch.bool)
    observed_mask[observed_indices] = True

    return observed_indices, missing_indices, X_observed, X_original, observed_mask
