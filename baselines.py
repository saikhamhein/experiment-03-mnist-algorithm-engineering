"""Recreate the two historical comparator exports from training data alone.

Experiment 1 used a 6x6 compass descriptor, a bias *before* the products,
four OpenBLAS threads and a different L-BFGS stopping tolerance. Refit only
the selected trajectory, without repeating the earlier architecture search.
"""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from data import N, train
from features import extract


def residual(scores, y):
    rows = np.arange(len(y))
    scores -= scores.max(1, keepdims=True)
    loss = -scores[rows, y].sum(dtype=np.float64)
    np.exp(scores, out=scores)
    total = scores.sum(1)
    loss += np.log(total).sum(dtype=np.float64)
    scores /= total[:, None]
    scores[rows, y] -= 1
    return loss, scores


def fit(x, y):
    def objective(p):
        w = p.astype(np.float32).reshape(-1, 10)
        loss, errors = residual(x @ w, y)
        grad = x.T @ errors + 10 * w
        return loss + 5 * (p @ p), grad.ravel().astype(float)

    result = minimize(objective, np.zeros(x.shape[1] * 10), jac=True, method="L-BFGS-B",
                      options={"maxiter": 100, "ftol": 1e-7})
    w = result.x.reshape(-1, 10).astype(np.float32)
    return w, residual(x @ w, y)[1]


def export(w, pairs, mean, scale):
    # Undo the training transform, including both linear terms of each product.
    d = len(mean)
    w, mean, scale = w.astype(float), mean.astype(float), float(scale)
    linear, bias = w[:d] / scale, w[d].copy()
    products = w[d + 1:] / scale**2
    if pairs:
        i, j = zip(*pairs)
        np.add.at(linear, list(i), -products * mean[list(j), None])
        np.add.at(linear, list(j), -products * mean[list(i), None])
        bias += (mean[list(i)] * mean[list(j)]) @ products
    bias -= mean @ (w[:d] / scale)
    return dict(pairs=np.asarray(pairs, int).tolist(),
                weights=np.vstack([linear, products]).astype(np.float32).tolist(),
                bias=bias.astype(np.float32).tolist())


def rebuild():
    out = Path("prior/results")
    out.mkdir(parents=True, exist_ok=True)
    images, y = train()
    start = perf_counter()
    x = extract(images)
    mean = x[:N].mean(0, dtype=np.float64).astype(np.float32)
    x -= mean
    scale = x[:N].std()
    x /= scale
    z = np.column_stack([x, np.ones(len(x), np.float32)])
    models = {}
    pairs = []
    design = z
    for budget in (0, 64, 192, 448):
        if budget:
            a = x[:N].copy()
            importance = np.zeros((a.shape[1], a.shape[1]), np.float64)
            for r in errors.T:
                importance += (a.T @ (a * r[:, None]))**2
            importance[np.tril_indices(len(importance), -1)] = -np.inf
            if pairs:
                importance[tuple(zip(*pairs))] = -np.inf
            ids = np.argsort(-importance.ravel(), kind="stable")[:budget - len(pairs)]
            pairs.extend(zip(*np.unravel_index(ids, importance.shape)))
            i, j = zip(*pairs)
            design = np.column_stack([z, z[:, i] * z[:, j]])
        w, errors = fit(design[:N], y[:N])
        if budget in (0, 448):
            name = "linear" if budget == 0 else "expression"
            models[name] = {"seconds": perf_counter() - start}
            program = export(w, pairs, mean, scale)
            (out / f"{name}.json").write_text(json.dumps(program))
        start = perf_counter()
    (out / "lock.json").write_text(json.dumps({"models": models}))


if __name__ == "__main__":
    rebuild()
