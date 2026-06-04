import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, f1_score, normalized_mutual_info_score


def evaluate_clustering(embeddings, labels, num_clusters=None, num_seeds=10):
    """Run K-means on final node representations."""
    embeddings = np.asarray(embeddings, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if num_clusters is None:
        num_clusters = len(np.unique(labels))

    nmis, aris, accs, macro_f1s = [], [], [], []
    for seed in range(num_seeds):
        pred = KMeans(
            n_clusters=num_clusters,
            n_init=10,
            random_state=42 + seed,
        ).fit_predict(embeddings)
        mapped = _hungarian_match(labels, pred)
        nmis.append(normalized_mutual_info_score(labels, pred, average_method="arithmetic"))
        aris.append(adjusted_rand_score(labels, pred))
        accs.append(np.mean(mapped == labels))
        macro_f1s.append(f1_score(labels, mapped, average="macro"))

    result = {
        "nmi": float(np.mean(nmis)),
        "ari": float(np.mean(aris)),
        "acc": float(np.mean(accs)),
        "macro_f1": float(np.mean(macro_f1s)),
    }
    if num_seeds > 1:
        result.update({
            "nmi_std": float(np.std(nmis, ddof=1)),
            "ari_std": float(np.std(aris, ddof=1)),
            "acc_std": float(np.std(accs, ddof=1)),
            "macro_f1_std": float(np.std(macro_f1s, ddof=1)),
        })
    return result


def format_clustering_metrics(metrics):
    return (
        f"NMI={metrics['nmi']:.4f}+-{metrics.get('nmi_std', 0.0):.4f} "
        f"ARI={metrics['ari']:.4f}+-{metrics.get('ari_std', 0.0):.4f} "
        f"ACC={metrics['acc']:.4f}+-{metrics.get('acc_std', 0.0):.4f} "
        f"Macro-F1={metrics['macro_f1']:.4f}+-{metrics.get('macro_f1_std', 0.0):.4f}"
    )


def _hungarian_match(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    true_labels = np.unique(y_true)
    pred_labels = np.unique(y_pred)
    cost = np.zeros((len(true_labels), len(pred_labels)), dtype=np.int64)
    for i, t in enumerate(true_labels):
        for j, p in enumerate(pred_labels):
            cost[i, j] = -np.sum((y_true == t) & (y_pred == p))

    row_ind, col_ind = linear_sum_assignment(cost)
    mapping = {pred_labels[j]: true_labels[i] for i, j in zip(row_ind, col_ind)}
    return np.asarray([mapping.get(p, p) for p in y_pred], dtype=np.int64)
