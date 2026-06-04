import numpy as np
import scipy.sparse as sp
import torch
from collections import defaultdict


def compute_cooccurrence_weights(adj, num_walks=10, walk_length=40,
                                  window_size=5, p=1.0, q=1.0):
    """
    Compute node co-occurrence statistics from biased random walks.

    Uses Node2Vec-style biased random walks (Grover & Leskovec, 2016) to
    capture high-order structural proximity. For each node pair (i,j), counts
    how often they co-occur within a context window, producing an explicit
    co-occurrence matrix.

    Inspired by the general idea of leveraging random-walk context for
    graph representation (as in DeepWalk, Node2Vec, and CoANE). Note: CoANE
    uses CNN to encode context sequences implicitly; our approach constructs
    an explicit co-occurrence matrix for use in attribute propagation, which
    is a different application of the random-walk context concept.

    Args:
        adj: scipy.sparse.csr_matrix (N x N)
        num_walks: number of walks per node
        walk_length: length of each walk
        window_size: context window size
        p: return parameter (Node2Vec)
        q: in-out parameter (Node2Vec)

    Returns:
        torch.sparse.FloatTensor (N x N), normalized co-occurrence weights
    """
    num_nodes = adj.shape[0]

    # Build adjacency list and neighbor set
    adj_list, adj_set = _build_adj_list(adj)

    # Generate random walks
    walks = _simulate_walks(adj_list, adj_set, num_nodes, num_walks, walk_length, p, q)

    # Count co-occurrences within windows
    cooccur = defaultdict(float)
    for walk in walks:
        for i, node_i in enumerate(walk):
            start = max(0, i - window_size)
            end = min(len(walk), i + window_size + 1)
            for j in range(start, end):
                if i != j:
                    cooccur[(node_i, walk[j])] += 1.0

    # Build sparse matrix
    if len(cooccur) == 0:
        indices = torch.zeros(2, 0, dtype=torch.long)
        vals = torch.zeros(0)
    else:
        rows, cols, val_list = [], [], []
        for (i, j), v in cooccur.items():
            rows.append(i)
            cols.append(j)
            val_list.append(v)
        rows = torch.LongTensor(rows)
        cols = torch.LongTensor(cols)
        vals = torch.FloatTensor(val_list)
        indices = torch.stack([rows, cols])

    cooccur_matrix = torch.sparse_coo_tensor(
        indices, vals, (num_nodes, num_nodes)
    ).coalesce()

    # Row normalize in sparse format to avoid N x N dense allocation
    cooccur_matrix = cooccur_matrix.coalesce()
    if cooccur_matrix.values().numel() == 0:
        return cooccur_matrix

    indices = cooccur_matrix.indices()
    values = cooccur_matrix.values()
    # Compute row sums via scatter_add
    row_sums = torch.zeros(num_nodes, dtype=values.dtype)
    row_sums.scatter_add_(0, indices[0], values)
    row_sums = row_sums.clamp(min=1e-8)
    # Normalize
    norm_values = values / row_sums[indices[0]]
    return torch.sparse_coo_tensor(indices, norm_values, (num_nodes, num_nodes))


def _build_adj_list(adj):
    """Build adjacency list (list) and neighbor set (set) from scipy sparse matrix."""
    adj_csr = adj.tocsr()
    adj_list = {}
    adj_set = {}
    for i in range(adj_csr.shape[0]):
        neighbors = adj_csr[i].indices.tolist()
        adj_list[i] = neighbors
        adj_set[i] = set(neighbors)
    return adj_list, adj_set


def _simulate_walks(adj_list, adj_set, num_nodes, num_walks, walk_length, p, q):
    """Generate random walks using Node2Vec-style biased sampling."""
    walks = []
    nodes = list(range(num_nodes))

    for _ in range(num_walks):
        np.random.shuffle(nodes)
        for start_node in nodes:
            walk = [start_node]
            for step in range(walk_length - 1):
                cur = walk[-1]
                neighbors = adj_list.get(cur, [])
                if len(neighbors) == 0:
                    break

                if len(walk) == 1 or (p == 1.0 and q == 1.0):
                    # Uniform random selection
                    walk.append(neighbors[np.random.randint(len(neighbors))])
                else:
                    prev = walk[-2]
                    prev_neighbors = adj_set.get(prev, set())
                    # Biased sampling with p, q parameters
                    probabilities = []
                    for nbr in neighbors:
                        if nbr == prev:
                            probabilities.append(1.0 / p)
                        elif nbr in prev_neighbors:  # O(1) set lookup
                            probabilities.append(1.0)
                        else:
                            probabilities.append(1.0 / q)
                    probabilities = np.array(probabilities)
                    probabilities /= probabilities.sum()
                    idx = np.random.choice(len(neighbors), p=probabilities)
                    walk.append(neighbors[idx])

            walks.append(walk)

    return walks
