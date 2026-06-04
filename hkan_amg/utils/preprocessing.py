import torch
import numpy as np
import scipy.sparse as sp


def _get_undirected_edges(adj):
    """Return unique undirected edges from a symmetric adjacency matrix."""
    adj_coo = sp.coo_matrix(adj)
    upper_mask = adj_coo.row < adj_coo.col
    return np.column_stack([adj_coo.row[upper_mask], adj_coo.col[upper_mask]]).astype(np.int64)


def _build_symmetric_adj_from_edges(num_nodes, undirected_edges):
    """Build a symmetric csr adjacency from unique undirected edges."""
    undirected_edges = np.asarray(undirected_edges, dtype=np.int64).reshape(-1, 2)
    if undirected_edges.size == 0:
        return sp.csr_matrix((num_nodes, num_nodes), dtype=np.float32)

    row = np.concatenate([undirected_edges[:, 0], undirected_edges[:, 1]])
    col = np.concatenate([undirected_edges[:, 1], undirected_edges[:, 0]])
    data = np.ones(len(row), dtype=np.float32)
    return sp.csr_matrix((data, (row, col)), shape=(num_nodes, num_nodes))


def edge_array_to_forbidden_set(edge_array):
    """Convert undirected edge pairs into a directed forbidden-edge set."""
    edge_array = np.asarray(edge_array, dtype=np.int64).reshape(-1, 2)
    forbidden = set()
    for r, c in edge_array:
        forbidden.add((int(r), int(c)))
        forbidden.add((int(c), int(r)))
    return forbidden


def remove_undirected_edges_from_adj(adj, heldout_edges):
    """Return a symmetric adjacency with the given undirected edges removed."""
    heldout_edges = np.asarray(heldout_edges, dtype=np.int64).reshape(-1, 2)
    if heldout_edges.size == 0:
        return adj.copy().tocsr()

    all_edges = _get_undirected_edges(adj)
    remove_set = {
        (int(min(u, v)), int(max(u, v)))
        for u, v in heldout_edges.tolist()
    }
    keep_edges = np.asarray(
        [edge for edge in all_edges if (int(edge[0]), int(edge[1])) not in remove_set],
        dtype=np.int64,
    )
    return _build_symmetric_adj_from_edges(adj.shape[0], keep_edges)


def _find_bridge_edge_indices(num_nodes, undirected_edges):
    """Find bridges in an undirected graph using iterative Tarjan DFS in O(V+E)."""
    undirected_edges = np.asarray(undirected_edges, dtype=np.int64).reshape(-1, 2)
    adjacency = [[] for _ in range(num_nodes)]
    for edge_id, (u, v) in enumerate(undirected_edges):
        u = int(u)
        v = int(v)
        adjacency[u].append((v, edge_id))
        adjacency[v].append((u, edge_id))

    disc = np.full(num_nodes, -1, dtype=np.int64)
    low = np.full(num_nodes, -1, dtype=np.int64)
    time_counter = 0
    bridge_ids = set()

    for node in range(num_nodes):
        if disc[node] != -1:
            continue

        disc[node] = time_counter
        low[node] = time_counter
        time_counter += 1
        # frame = [node, parent_node, parent_edge_id, next_adj_idx]
        stack = [[node, -1, -1, 0]]

        while stack:
            cur, parent, parent_edge_id, next_idx = stack[-1]

            if next_idx < len(adjacency[cur]):
                nei, edge_id = adjacency[cur][next_idx]
                stack[-1][3] += 1

                if edge_id == parent_edge_id:
                    continue

                if disc[nei] == -1:
                    disc[nei] = time_counter
                    low[nei] = time_counter
                    time_counter += 1
                    stack.append([nei, cur, edge_id, 0])
                else:
                    low[cur] = min(low[cur], disc[nei])
                continue

            stack.pop()
            if parent != -1:
                low[parent] = min(low[parent], low[cur])
                if low[cur] > disc[parent]:
                    bridge_ids.add(parent_edge_id)

    return bridge_ids


def _sample_unique_negative_edges(
    adj_set,
    num_nodes,
    num_neg,
    rng,
    max_attempt_factor=40,
    forbidden_set=None,
):
    if num_neg <= 0:
        return np.zeros((0, 2), dtype=np.int64)

    neg = []
    neg_set = set()
    forbidden_set = forbidden_set or set()
    max_attempts = max(num_neg * max_attempt_factor, 1000)
    attempts = 0

    while len(neg) < num_neg and attempts < max_attempts:
        batch_size = min(max((num_neg - len(neg)) * 4, 256), 4096)
        r_batch = rng.randint(0, num_nodes, size=batch_size)
        c_batch = rng.randint(0, num_nodes, size=batch_size)
        for r, c in zip(r_batch, c_batch):
            if r == c:
                continue
            if (r, c) in adj_set or (c, r) in adj_set:
                continue
            if (r, c) in forbidden_set or (c, r) in forbidden_set:
                continue
            if (r, c) in neg_set or (c, r) in neg_set:
                continue
            neg_set.add((r, c))
            neg_set.add((c, r))
            neg.append([r, c])
            if len(neg) >= num_neg:
                break
        attempts += batch_size

    if len(neg) < num_neg:
        raise ValueError(
            f"Unable to sample {num_neg} unique negative edges from a graph with "
            f"{num_nodes} nodes after {attempts} attempts."
        )

    return np.asarray(neg, dtype=np.int64)


def normalize_adjacency(adj):
    """
    Symmetric normalization with self-loops: D^{-1/2} (A + I) D^{-1/2}.

    Args:
        adj: scipy.sparse.csr_matrix (N x N)

    Returns:
        torch.sparse.FloatTensor (N x N)
    """
    adj = adj + sp.eye(adj.shape[0])
    adj = sp.coo_matrix(adj)
    rowsum = np.array(adj.sum(1)).flatten()
    d_inv_sqrt = np.power(rowsum, -0.5)
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    adj_norm = d_mat_inv_sqrt.dot(adj).dot(d_mat_inv_sqrt).tocoo()

    indices = torch.LongTensor(np.vstack((adj_norm.row, adj_norm.col)))
    values = torch.FloatTensor(adj_norm.data)
    return torch.sparse_coo_tensor(indices, values, torch.Size(adj_norm.shape))


def get_propagation_matrix(adj):
    """
    Compute symmetric-normalized adjacency (with self-loops) for feature propagation.
    Same as normalize_adjacency but returns in a format suitable for spmm.

    Args:
        adj: scipy.sparse.csr_matrix (N x N)

    Returns:
        torch.sparse.FloatTensor (N x N)
    """
    return normalize_adjacency(adj)


def compute_attribute_similarity_graph(features, observed_indices, k=10):
    """
    Build k-NN cosine similarity graph in attribute space.

    Inspired by separate structure and attribute graph modeling, but
    implemented differently: DCNE uses a node-attribute bipartite
    graph with GAT attention; we construct a node-node kNN similarity graph
    (closer to AM-GCN's approach). This provides attribute-space neighborhood
    information as a complement to the structural adjacency.

    Args:
        features: torch.FloatTensor (N x F)
        observed_indices: torch.LongTensor, indices of observed nodes
        k: number of nearest neighbors

    Returns:
        torch.sparse.FloatTensor (N x N), normalized attribute similarity adjacency
    """
    num_nodes = features.shape[0]

    # Normalize features for cosine similarity
    norms = features.norm(dim=1, keepdim=True).clamp(min=1e-8)
    features_norm = features / norms

    # Note: Missing nodes (with zero features) get zero cosine similarity with all nodes,
    # so their kNN edges have value 0 and are effectively removed after normalization.
    # The observed_indices parameter is accepted for API consistency but the kNN is
    # computed over all nodes (missing nodes contribute zero-weight edges).
    # For memory efficiency, compute in chunks for large graphs
    # Clamp k to avoid topk crash when num_nodes <= k
    k = min(k, num_nodes - 1) if num_nodes > 1 else 0
    if k == 0:
        # Degenerate graph: return identity-only normalized adjacency
        return _normalize_sparse(torch.sparse_coo_tensor(
            torch.zeros(2, 0, dtype=torch.long), torch.zeros(0),
            (num_nodes, num_nodes)
        ))
    if num_nodes > 5000:
        return _build_knn_graph_chunked(features_norm, k, num_nodes)
    else:
        sim = torch.mm(features_norm, features_norm.t())
        sim.fill_diagonal_(0)  # remove self-loops

        # Top-k per row
        topk_vals, topk_idx = sim.topk(k, dim=1)

        # Build sparse adjacency
        row_idx = torch.arange(num_nodes, device=features_norm.device).unsqueeze(1).expand(-1, k).reshape(-1)
        col_idx = topk_idx.reshape(-1)
        values = topk_vals.reshape(-1).clamp(min=0)

        # Symmetrize (average duplicate entries rather than sum)
        all_row = torch.cat([row_idx, col_idx])
        all_col = torch.cat([col_idx, row_idx])
        all_val = torch.cat([values, values])

        indices = torch.stack([all_row, all_col])
        # Sum of values for duplicate edges
        val_sum = torch.sparse_coo_tensor(
            indices, all_val, (num_nodes, num_nodes)
        ).coalesce()
        # Count of entries per edge (1 or 2)
        edge_count = torch.sparse_coo_tensor(
            indices, torch.ones_like(all_val), (num_nodes, num_nodes)
        ).coalesce()
        # Average = sum / count
        adj_attr = torch.sparse_coo_tensor(
            val_sum.indices(),
            val_sum.values() / edge_count.values(),
            (num_nodes, num_nodes)
        )

        # Normalize
        return _normalize_sparse(adj_attr)


def _build_knn_graph_chunked(features_norm, k, num_nodes, chunk_size=1000):
    """Build kNN graph in chunks to save memory for large graphs."""
    rows, cols, vals = [], [], []

    for start in range(0, num_nodes, chunk_size):
        end = min(start + chunk_size, num_nodes)
        sim_chunk = torch.mm(features_norm[start:end], features_norm.t())

        # Zero out self-similarities
        for i in range(start, end):
            sim_chunk[i - start, i] = 0

        topk_vals, topk_idx = sim_chunk.topk(k, dim=1)

        batch_size = end - start
        row_idx = torch.arange(start, end, device=features_norm.device).unsqueeze(1).expand(-1, k).reshape(-1)
        col_idx = topk_idx.reshape(-1)
        row_vals = topk_vals.reshape(-1).clamp(min=0)

        rows.append(row_idx)
        cols.append(col_idx)
        vals.append(row_vals)

    all_row = torch.cat(rows)
    all_col = torch.cat(cols)
    all_val = torch.cat(vals)

    # Symmetrize (average duplicate entries rather than sum)
    sym_row = torch.cat([all_row, all_col])
    sym_col = torch.cat([all_col, all_row])
    sym_val = torch.cat([all_val, all_val])

    indices = torch.stack([sym_row, sym_col])
    val_sum = torch.sparse_coo_tensor(
        indices, sym_val, (num_nodes, num_nodes)
    ).coalesce()
    edge_count = torch.sparse_coo_tensor(
        indices, torch.ones_like(sym_val), (num_nodes, num_nodes)
    ).coalesce()
    adj_attr = torch.sparse_coo_tensor(
        val_sum.indices(),
        val_sum.values() / edge_count.values(),
        (num_nodes, num_nodes)
    )

    return _normalize_sparse(adj_attr)


def _normalize_sparse(adj_sparse):
    """Symmetric normalize a sparse tensor: D^{-1/2} A D^{-1/2} with self-loops."""
    num_nodes = adj_sparse.shape[0]
    adj_sparse = adj_sparse.coalesce()

    # Add self-loops in sparse format
    self_loop_idx = torch.arange(num_nodes, device=adj_sparse.device)
    self_loop_indices = torch.stack([self_loop_idx, self_loop_idx])
    self_loop_values = torch.ones(num_nodes, device=adj_sparse.device)

    indices = torch.cat([adj_sparse.indices(), self_loop_indices], dim=1)
    values = torch.cat([adj_sparse.values(), self_loop_values])
    adj_with_loops = torch.sparse_coo_tensor(
        indices, values, (num_nodes, num_nodes)
    ).coalesce()

    # Compute degree via scatter_add
    idx = adj_with_loops.indices()
    vals = adj_with_loops.values()
    rowsum = torch.zeros(num_nodes, dtype=vals.dtype, device=vals.device)
    rowsum.scatter_add_(0, idx[0], vals)
    rowsum = rowsum.clamp(min=1e-8)

    # D^{-1/2} A D^{-1/2}
    d_inv_sqrt = rowsum.pow(-0.5)
    d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
    norm_vals = d_inv_sqrt[idx[0]] * vals * d_inv_sqrt[idx[1]]

    return torch.sparse_coo_tensor(idx, norm_vals, (num_nodes, num_nodes)).coalesce()


def split_edges_bridge_safe(adj, val_ratio=0.02, seed=42):
    """
    Bridge-safe selection split for training-time model selection.

    Samples validation positive edges only from the non-bridge edge set, so
    removing them keeps the train graph connected inside every original
    connected component.

    Returns:
        adj_train: csr_matrix train-only adjacency
        val_pos: (K, 2) held-out positive edges
        val_neg: (K, 2) held-out negative edges
        metadata: dict with split statistics
    """
    if not 0.0 <= float(val_ratio) < 1.0:
        raise ValueError(f"val_ratio must satisfy 0 <= ratio < 1, got {val_ratio}.")

    num_nodes = adj.shape[0]
    all_edges = _get_undirected_edges(adj)
    num_edges = len(all_edges)
    if num_edges == 0:
        raise ValueError("split_edges_bridge_safe() received a graph with no undirected edges.")

    if float(val_ratio) == 0.0:
        metadata = {
            "val_ratio": 0.0,
            "num_total_edges": int(num_edges),
            "num_bridges": int(len(_find_bridge_edge_indices(num_nodes, all_edges))),
            "num_candidate_edges": int(num_edges),
            "num_val_edges": 0,
            "bridge_safe": True,
            "split_seed": int(seed),
        }
        return adj.copy().tocsr(), np.zeros((0, 2), dtype=np.int64), np.zeros((0, 2), dtype=np.int64), metadata

    num_val = int(np.floor(num_edges * val_ratio))
    if num_val == 0:
        raise ValueError(
            f"val_ratio={val_ratio} yields zero held-out validation edges for "
            f"a graph with {num_edges} undirected edges."
        )

    rng = np.random.RandomState(seed)
    bridge_ids = _find_bridge_edge_indices(num_nodes, all_edges)
    candidate_ids = np.array(
        [idx for idx in range(num_edges) if idx not in bridge_ids],
        dtype=np.int64,
    )
    if len(candidate_ids) < num_val:
        raise ValueError(
            f"Bridge-safe selection split requested {num_val} validation edges, "
            f"but only {len(candidate_ids)} non-bridge edges are available."
        )

    chosen_ids = rng.choice(candidate_ids, size=num_val, replace=False)
    chosen_set = set(int(idx) for idx in chosen_ids.tolist())
    val_pos = all_edges[chosen_ids]
    train_edges = np.asarray(
        [edge for idx, edge in enumerate(all_edges) if idx not in chosen_set],
        dtype=np.int64,
    )

    adj_train = _build_symmetric_adj_from_edges(num_nodes, train_edges)

    adj_coo = sp.coo_matrix(adj)
    adj_set = set(zip(adj_coo.row.tolist(), adj_coo.col.tolist()))
    val_neg = _sample_unique_negative_edges(adj_set, num_nodes, num_val, rng)

    metadata = {
        "val_ratio": float(val_ratio),
        "num_total_edges": int(num_edges),
        "num_bridges": int(len(bridge_ids)),
        "num_candidate_edges": int(len(candidate_ids)),
        "num_val_edges": int(num_val),
        "bridge_safe": True,
        "split_seed": int(seed),
    }
    return adj_train, val_pos, val_neg, metadata


def split_feature_entries_for_validation(features, observed_indices, val_ratio=0.05, seed=42):
    """
    Balanced feature-entry held-out validation split on observed nodes only.

    Positive validation entries are sampled from non-zero entries and then
    zeroed in the training input. Negative validation entries are sampled
    from zero entries in equal number and are used only for validation scoring.

    Returns:
        X_train_view: features with held-out positive validation entries zeroed
        val_mask: (N, F) boolean mask over selected validation entries
        metadata: dict with split statistics
    """
    if not 0.0 <= float(val_ratio) < 1.0:
        raise ValueError(f"val_ratio must satisfy 0 <= ratio < 1, got {val_ratio}.")

    num_nodes, num_features = features.shape
    observed_indices = observed_indices.long()
    observed_features = features[observed_indices]
    pos_coords_local = (observed_features != 0).nonzero(as_tuple=False)
    num_pos_candidates = int(pos_coords_local.shape[0])
    num_observed_nodes = int(observed_indices.numel())
    num_zero_candidates = int(num_observed_nodes * num_features - num_pos_candidates)

    if float(val_ratio) == 0.0:
        metadata = {
            "val_ratio": 0.0,
            "num_observed_nodes": num_observed_nodes,
            "num_positive_candidates": num_pos_candidates,
            "num_negative_candidates": num_zero_candidates,
            "num_positive_selected": 0,
            "num_negative_selected": 0,
            "balanced": True,
            "sample_space": "observed_nodes_only",
            "split_seed": int(seed),
        }
        return features.clone(), torch.zeros_like(features, dtype=torch.bool), metadata

    if num_pos_candidates == 0:
        raise ValueError("split_feature_entries_for_validation() found zero non-zero candidates.")

    num_val_pos = int(np.floor(num_pos_candidates * val_ratio))
    if num_val_pos == 0:
        raise ValueError(
            f"val_ratio={val_ratio} yields zero positive validation entries for "
            f"{num_pos_candidates} non-zero observed entries."
        )
    if num_zero_candidates < num_val_pos:
        raise ValueError(
            f"Not enough zero entries to build a balanced validation set: "
            f"need {num_val_pos}, found {num_zero_candidates}."
        )

    rng = np.random.RandomState(seed)
    chosen_pos = rng.choice(num_pos_candidates, size=num_val_pos, replace=False)
    selected_pos_local = pos_coords_local[chosen_pos]

    X_train_view = features.clone()
    val_mask = torch.zeros_like(features, dtype=torch.bool)

    pos_rows_global = observed_indices[selected_pos_local[:, 0]]
    pos_cols = selected_pos_local[:, 1]
    X_train_view[pos_rows_global, pos_cols] = 0.0
    val_mask[pos_rows_global, pos_cols] = True

    pos_flat = set(
        (selected_pos_local[:, 0].cpu().numpy() * num_features + selected_pos_local[:, 1].cpu().numpy()).tolist()
    )
    all_nonzero_flat = set(
        (pos_coords_local[:, 0].cpu().numpy() * num_features + pos_coords_local[:, 1].cpu().numpy()).tolist()
    )

    neg_flat = set()
    neg_rows_local = []
    neg_cols = []
    max_attempts = max(num_val_pos * 40, 1000)
    attempts = 0
    while len(neg_rows_local) < num_val_pos and attempts < max_attempts:
        batch_size = min(max((num_val_pos - len(neg_rows_local)) * 4, 256), 4096)
        row_batch = rng.randint(0, num_observed_nodes, size=batch_size)
        col_batch = rng.randint(0, num_features, size=batch_size)
        for row_local, col in zip(row_batch, col_batch):
            flat = int(row_local) * num_features + int(col)
            if flat in all_nonzero_flat or flat in neg_flat or flat in pos_flat:
                continue
            neg_flat.add(flat)
            neg_rows_local.append(int(row_local))
            neg_cols.append(int(col))
            if len(neg_rows_local) >= num_val_pos:
                break
        attempts += batch_size

    if len(neg_rows_local) < num_val_pos:
        raise ValueError(
            f"Unable to sample {num_val_pos} balanced zero validation entries "
            f"after {attempts} attempts."
        )

    neg_rows_global = observed_indices[torch.tensor(neg_rows_local, dtype=torch.long)]
    neg_cols = torch.tensor(neg_cols, dtype=torch.long)
    val_mask[neg_rows_global, neg_cols] = True

    metadata = {
        "val_ratio": float(val_ratio),
        "num_observed_nodes": num_observed_nodes,
        "num_positive_candidates": int(num_pos_candidates),
        "num_negative_candidates": int(num_zero_candidates),
        "num_positive_selected": int(num_val_pos),
        "num_negative_selected": int(num_val_pos),
        "balanced": True,
        "sample_space": "observed_nodes_only",
        "split_seed": int(seed),
    }
    return X_train_view, val_mask, metadata


def split_edges(adj, val_ratio=0.05, test_ratio=0.10, seed=42):
    """
    Split edges into train/val/test for standard GAE link prediction evaluation.

    Following the standard protocol used in GAE/VGAE and HKANLP:
    - 85% train, 5% val, 10% test (default)
    - Negative edges sampled for val and test sets

    Args:
        adj: scipy.sparse matrix (N x N), symmetric, no self-loops
        val_ratio: fraction of edges for validation
        test_ratio: fraction of edges for testing
        seed: random seed

    Returns:
        adj_train: scipy.sparse.csr_matrix, symmetric adjacency from train edges only
        val_pos: np.ndarray (K_val, 2), positive validation edges
        val_neg: np.ndarray (K_val, 2), negative validation edges
        test_pos: np.ndarray (K_test, 2), positive test edges
        test_neg: np.ndarray (K_test, 2), negative test edges
    """
    if not (0.0 <= val_ratio < 1.0 and 0.0 <= test_ratio < 1.0):
        raise ValueError("val_ratio and test_ratio must satisfy 0 <= ratio < 1.")
    if val_ratio + test_ratio >= 1.0:
        raise ValueError("val_ratio + test_ratio must be < 1 for a non-empty train graph.")

    rng = np.random.RandomState(seed)

    # Extract upper-triangle edges (undirected, no duplicates)
    adj_coo = sp.coo_matrix(adj)
    upper_mask = adj_coo.row < adj_coo.col
    edges = np.column_stack([adj_coo.row[upper_mask], adj_coo.col[upper_mask]])

    num_edges = len(edges)
    if num_edges == 0:
        raise ValueError("split_edges() received a graph with no undirected edges.")

    num_test = int(np.floor(num_edges * test_ratio))
    num_val = int(np.floor(num_edges * val_ratio))
    if test_ratio > 0.0 and num_test == 0:
        raise ValueError(
            f"test_ratio={test_ratio} yields zero test edges for a graph with {num_edges} edges."
        )
    if val_ratio > 0.0 and num_val == 0:
        raise ValueError(
            f"val_ratio={val_ratio} yields zero validation edges for a graph with {num_edges} edges."
        )

    # Shuffle and split
    perm = rng.permutation(num_edges)
    test_pos = edges[perm[:num_test]]
    val_pos = edges[perm[num_test:num_test + num_val]]
    train_edges = edges[perm[num_test + num_val:]]
    if len(train_edges) == 0:
        raise ValueError("split_edges() produced an empty training graph.")

    # Build adj_train (symmetric)
    num_nodes = adj.shape[0]
    row = np.concatenate([train_edges[:, 0], train_edges[:, 1]])
    col = np.concatenate([train_edges[:, 1], train_edges[:, 0]])
    data = np.ones(len(row))
    adj_train = sp.csr_matrix((data, (row, col)), shape=(num_nodes, num_nodes))

    # Sample negative edges
    adj_set = set(zip(adj_coo.row.tolist(), adj_coo.col.tolist()))

    test_neg = _sample_unique_negative_edges(adj_set, num_nodes, num_test, rng)
    forbidden_neg = set(map(tuple, test_neg.tolist()))
    val_neg = _sample_unique_negative_edges(
        adj_set,
        num_nodes,
        num_val,
        rng,
        forbidden_set=forbidden_neg,
    )

    return adj_train, val_pos, val_neg, test_pos, test_neg


def edge_index_from_adj(adj):
    """Convert scipy sparse adjacency to PyG edge_index format."""
    adj_coo = sp.coo_matrix(adj)
    return torch.LongTensor(np.vstack((adj_coo.row, adj_coo.col)))
