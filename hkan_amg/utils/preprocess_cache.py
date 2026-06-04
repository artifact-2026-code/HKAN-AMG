import hashlib
import json
import os
import shutil

import numpy as np
import torch


def resolve_preprocess_cache_dir(data_dir, cache_dir=None):
    if cache_dir:
        return cache_dir
    return os.path.join(data_dir, "_preprocess_cache")


def hash_sparse_matrix(adj):
    adj_csr = adj.tocsr()
    h = hashlib.sha256()
    h.update(np.asarray(adj_csr.shape, dtype=np.int64).tobytes())
    h.update(adj_csr.indptr.astype(np.int64, copy=False).tobytes())
    h.update(adj_csr.indices.astype(np.int64, copy=False).tobytes())
    h.update(np.asarray(adj_csr.data).tobytes())
    return h.hexdigest()[:24]


def hash_tensor(tensor):
    arr = tensor.detach().cpu().contiguous().numpy()
    h = hashlib.sha256()
    h.update(str(arr.dtype).encode("utf-8"))
    h.update(np.asarray(arr.shape, dtype=np.int64).tobytes())
    h.update(arr.tobytes())
    return h.hexdigest()[:24]


def _hash_metadata(metadata):
    encoded = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


def context_cache_path(cache_dir, adj, *, seed, num_walks, walk_length, window_size, p, q):
    metadata = {
        "kind": "context_cooccurrence",
        "version": 1,
        "adj_hash": hash_sparse_matrix(adj),
        "seed": int(seed),
        "num_walks": int(num_walks),
        "walk_length": int(walk_length),
        "window_size": int(window_size),
        "p": float(p),
        "q": float(q),
    }
    return os.path.join(cache_dir, f"context_{_hash_metadata(metadata)}.pt"), metadata


def attr_graph_cache_path(cache_dir, features, observed_idx, *, k):
    metadata = {
        "kind": "attribute_knn_graph",
        "version": 1,
        "features_hash": hash_tensor(features),
        "observed_idx_hash": hash_tensor(observed_idx.long()),
        "device_type": str(features.device.type),
        "k": int(k),
    }
    return os.path.join(cache_dir, f"attr_knn_{_hash_metadata(metadata)}.pt"), metadata


def _clone_sparse_to_cpu(tensor):
    tensor = tensor.coalesce()
    return torch.sparse_coo_tensor(
        tensor.indices().detach().cpu(),
        tensor.values().detach().cpu(),
        tensor.size(),
    ).coalesce()


def load_or_build_sparse_tensor(cache_path, metadata, build_fn, label, enabled=True):
    if enabled and os.path.exists(cache_path):
        try:
            payload = torch.load(cache_path, map_location="cpu", weights_only=False)
            if isinstance(payload, dict) and payload.get("metadata") == metadata:
                cached = payload["tensor"].coalesce()
                print(f"Loaded cached {label}: {cache_path}")
                return cached
        except Exception as exc:
            print(f"Cache load failed for {label} ({exc}); rebuilding.")

    tensor = build_fn().coalesce()
    if enabled:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        tmp_path = f"{cache_path}.tmp.{os.getpid()}"
        payload = {
            "metadata": metadata,
            "tensor": _clone_sparse_to_cpu(tensor),
        }
        try:
            torch.save(payload, tmp_path)
            shutil.move(tmp_path, cache_path)
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            torch.save(payload, cache_path)
        print(f"Saved cached {label}: {cache_path}")
    return tensor
