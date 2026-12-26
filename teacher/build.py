"""Build breadth-first RCH splits so Holm correction sees a whole depth.

Per parent P (fit items of P only, U1 train events only):
  1. Behavior embedding: truncated SVD of the degree-normalized U1 x P matrix
     D_u^{-1/2} A D_i^{-1/2} (spectral co-clustering), item rows L2-normalized
     (Ng-Jordan-Weiss), so popularity does not drive the split. k = eigengap.
  2. K-means initial partition, then content-aware refinement maximizing
     J = Q_B^{U1} - lambda * CE_OOF (content classifier = standardized logistic regression).
  3. Validation: U2 modularity Q_B vs. a label-permutation null (Holm per depth),
     and content realizability R = (CE_prior - CE_content) / CE_prior on held-out
     val items whose labels come from behavior only.
"""
from collections import Counter
import warnings

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize

from scripts._stage import read, write
from teacher.modularity import modularity

TINY = 1e-6


def matrix(events, users, nitems):
    user_index = {user: row for row, user in enumerate(users)}
    rows, columns = [], []
    for user, item, _ in events:
        if user in user_index:
            rows.append(user_index[user])
            columns.append(item)
    result = sparse.csr_matrix((np.ones(len(rows), dtype="float32"), (rows, columns)), shape=(len(users), nitems))
    result.data[:] = 1
    return result


def edges(interactions):
    upper = sparse.triu(interactions.T @ interactions, k=1, format="coo")
    degree = np.asarray(interactions.sum(axis=0)).ravel()
    weight = upper.data / np.sqrt(degree[upper.row] * degree[upper.col])
    return upper.row, upper.col, weight


def score(labels, graph, k):
    return modularity(labels, *graph, k)["Q"]


def holm(candidates):
    ordered = sorted(candidates, key=lambda candidate: candidate["p"])
    prior = 0.0
    for position, candidate in enumerate(ordered):
        prior = max(prior, candidate["p"] * (len(ordered) - position))
        candidate["p_holm"] = min(prior, 1.0)


# ---------------------------------------------------------------- content classifier
def classifier(C, cfg, seed):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=C, max_iter=cfg["logistic_iterations"], random_state=seed))


def fit_quiet(model, X, y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", UserWarning)
        return model.fit(X, y)


def proba(model, X, k):
    """Class probabilities over all k classes, smoothed so CE stays finite."""
    out = np.zeros((len(X), k))
    out[:, model[-1].classes_] = model.predict_proba(X)
    out += TINY
    return out / out.sum(axis=1, keepdims=True)


def item_ce(probs, labels):
    return -np.log(probs[np.arange(len(labels)), labels])


def select_c(X, y, k, cfg, seed):
    """Pick C on an inner 80/20 split of the parent's fit items (smaller C wins ties)."""
    grid = cfg["c_grid"]
    if len(grid) == 1:
        return grid[0]
    _, counts = np.unique(y, return_counts=True)
    a, b = train_test_split(np.arange(len(y)), test_size=0.2, random_state=seed,
                            stratify=y if counts.min() >= 2 else None)
    scores = [(round(float(item_ce(proba(fit_quiet(classifier(c, cfg, seed), X[a], y[a]), X[b], k), y[b]).mean()), 6), c)
              for c in grid]
    return min(scores)[1]


def oof(X, y, k, C, cfg, seed):
    probs = np.zeros((len(y), k))
    folds = StratifiedKFold(n_splits=cfg["folds"], shuffle=True, random_state=seed)
    for train, test in folds.split(X, y):
        probs[test] = proba(fit_quiet(classifier(C, cfg, seed), X[train], y[train]), X[test], k)
    return probs


# ---------------------------------------------------------------- behavior embedding
def embed(left, u, columns):
    """Project item columns (users x m) with the parent's left basis: v = x^T U / s, scaled by s."""
    deg = np.asarray(columns.sum(axis=0)).ravel()
    inv = np.where(deg > 0, 1 / np.sqrt(np.maximum(deg, 1)), 0.0)
    x = (left @ columns @ sparse.diags(inv)).T
    return np.asarray(x @ u)  # == V * s for fit items


def eigengap_k(s, cfg, max_k):
    """Eigengap heuristic on the normalized spectrum (leading eigenvalue included)."""
    eigen = s ** 2
    choices = np.arange(cfg["min_clusters"], max_k + 1)
    gaps = eigen[choices - 1] - eigen[choices]
    return int(choices[np.argmax(gaps)])


def permutation_p(labels, graph, k, q, cfg, rng):
    """Monte-Carlo p with early stopping once p surely exceeds alpha (cannot pass Holm)."""
    total = cfg["permutations"]
    limit = int(np.ceil(cfg["alpha"] * (total + 1)))
    count = done = 0
    while done < total:
        block = min(500, total - done)
        count += sum(score(rng.permutation(labels), graph, k) >= q for _ in range(block))
        done += block
        if count >= limit:
            break
    return (1 + count) / (1 + done), done


def bootstrap_r(ce_prior, ce_content, reps, rng):
    n = len(ce_prior)
    values = np.empty(reps)
    for r in range(reps):
        i = rng.integers(0, n, size=n)
        values[r] = 1 - ce_content[i].mean() / max(ce_prior[i].mean(), 1e-12)
    return float(np.quantile(values, 0.025))


def candidate_splits(fit, val, u1, u2, features, cfg, rng, fit_graph):
    seed = int(rng.integers(2**31))
    users = np.asarray(u1[:, fit].getnnz(axis=1) > 0)
    behavior = u1[users][:, fit]
    support = np.asarray(behavior.getnnz(axis=0)) >= 1
    if support.sum() < 2 * cfg["min_size"] or not len(val):
        return []
    rank = min(cfg["rank"], int(support.sum()) - 2, behavior.shape[0] - 2)
    max_k = min(cfg["max_clusters"], int(support.sum()) // cfg["min_size"], rank - 1)
    if max_k < cfg["min_clusters"]:
        return []
    du = np.asarray(behavior.sum(axis=1)).ravel()
    left = sparse.diags(1 / np.sqrt(du))
    inv_i = np.where(support, 1 / np.sqrt(np.maximum(np.asarray(behavior.sum(axis=0)).ravel(), 1)), 0.0)
    X = (left @ behavior @ sparse.diags(inv_i)).tocsr()
    u, s, _ = svds(X, k=rank, random_state=seed)
    order = np.argsort(s)[::-1]
    u, s = u[:, order], s[order]
    k = eigengap_k(s, cfg, max_k)

    fit_vectors = normalize(embed(left, u, behavior))
    val_columns = u1[users][:, val]
    val_support = np.asarray(val_columns.getnnz(axis=0)) >= cfg["val_min_support"]
    if val_support.sum() < cfg["min_size"]:
        return []
    val_vectors = normalize(embed(left, u, val_columns[:, np.flatnonzero(val_support)]))

    initial = np.full(len(fit), -1)
    initial[support] = KMeans(n_clusters=k, n_init=cfg["kmeans_n_init"], random_state=seed).fit_predict(fit_vectors[support])
    minimum = max(cfg["min_size"], cfg["folds"])
    if np.bincount(initial[support], minlength=k).min() < minimum:
        return []
    X_fit = features[fit]
    C = select_c(X_fit[support], initial[support], k, cfg, seed)
    if (~support).any():  # fit items without U1 behavior get the content classifier's label
        model = fit_quiet(classifier(C, cfg, seed), X_fit[support], initial[support])
        initial[~support] = proba(model, X_fit[~support], k).argmax(axis=1)

    heldout_graph = edges(u2[:, fit])
    if not len(heldout_graph[0]) or not len(fit_graph[0]):
        return []
    results = []
    for weight in sorted(cfg["lambdas"]):
        labels = initial.copy()
        probs = oof(X_fit, labels, k, C, cfg, seed)
        objective = score(labels, fit_graph, k) - weight * item_ce(probs, labels).mean()
        for _ in range(cfg["iterations"] if weight > 0 else 0):
            centers = normalize(np.stack([fit_vectors[support & (labels == c)].mean(axis=0) for c in range(k)]))
            similarity = np.where(support[:, None], fit_vectors @ centers.T, 0.0)
            refined = (similarity + weight * np.log(probs)).argmax(axis=1)
            if np.array_equal(refined, labels) or np.bincount(refined, minlength=k).min() < minimum:
                break
            new_probs = oof(X_fit, refined, k, C, cfg, seed)
            new_objective = score(refined, fit_graph, k) - weight * item_ce(new_probs, refined).mean()
            if new_objective <= objective:
                break
            labels, probs, objective = refined, new_probs, new_objective
        if np.bincount(labels[support], minlength=k).min() < 1:
            continue

        centers = normalize(np.stack([fit_vectors[support & (labels == c)].mean(axis=0) for c in range(k)]))
        supported_labels = (val_vectors @ centers.T).argmax(axis=1)
        val_labels = np.full(len(val), -1, dtype=int)
        val_labels[val_support] = supported_labels
        model = fit_quiet(classifier(C, cfg, seed), X_fit, labels)
        ce_content = item_ce(proba(model, features[val[val_support]], k), supported_labels)
        prior = (np.bincount(labels, minlength=k) + 1.0) / (len(labels) + k)
        ce_prior = -np.log(prior[supported_labels])
        R = 1 - ce_content.mean() / ce_prior.mean()
        q = score(labels, heldout_graph, k)
        p, used = permutation_p(labels, heldout_graph, k, q, cfg, rng)
        results.append({
            "k": k, "lambda": weight, "C": C, "Q_B_U1": score(labels, fit_graph, k), "Q_B": q,
            "p": p, "permutations_used": used, "R": float(R),
            "R_lo": bootstrap_r(ce_prior, ce_content, cfg["bootstrap"], rng),
            "CE_prior": float(ce_prior.mean()), "CE_content": float(ce_content.mean()),
            "val_supported": int(val_support.sum()), "fit_without_u1": int((~support).sum()),
            "child_sizes": np.bincount(labels, minlength=k).tolist(),
            "objective": float(objective), "labels": labels, "val_labels": val_labels,
        })
    return results


def passes(candidate, cfg):
    return (candidate["p_holm"] <= cfg["alpha"] and candidate["Q_B"] >= cfg["min_q"]
            and candidate["R"] >= cfg["min_r"] and candidate["R_lo"] > 0)


def public_candidate(candidate):
    return {key: value for key, value in candidate.items() if key not in ("labels", "val_labels")}


def content_features(content, warm, cfg, seed):
    """Concatenated L2-normalized text/image CLIP, reduced by PCA fit on warm items only."""
    text = normalize(content["text"])
    image = normalize(content["image"])
    features = np.concatenate((text, image), axis=1)
    dim = cfg.get("content_pca")
    if dim:
        features = PCA(n_components=dim, random_state=seed).fit(features[warm]).transform(features)
    return features.astype(np.float64)


def execute(cfg, out, device):
    data = read(out / "events.json")
    settings = cfg["teacher"]
    with np.load(out / "content.npz") as content:
        warm = np.array(sorted(data["fit"] + data["item_val"]))
        features = content_features(content, warm, settings, cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    u1 = matrix(data["train"], data["U1"], len(features))
    u2 = matrix(data["train"], data["U2"], len(features))
    paths = {data["items"][i]: {"path": [], "depth": 0} for i in data["fit"]}
    queue = [([], np.array(data["fit"], dtype=int), np.array(data["item_val"], dtype=int))]
    nodes, summary = [], []
    for depth in range(1, settings["depth"] + 1):
        if not queue:
            break
        groups = []
        level_cfg = dict(settings, min_clusters=settings.get("root_min_clusters", settings["min_clusters"])) \
            if depth == 1 else settings
        for path, fit, val in queue:
            candidates = candidate_splits(fit, val, u1, u2, features, level_cfg, rng, edges(u1[:, fit]))
            groups.append((path, fit, val, candidates))
            print(f"depth {depth} parent {path}: {len(fit)} fit items, "
                  f"{[(c['k'], c['lambda'], round(c['Q_B'], 3), round(c['R'], 3)) for c in candidates]}", flush=True)
        holm([candidate for _, _, _, candidates in groups for candidate in candidates])
        queue = []
        accepted = []
        for path, fit, val, candidates in groups:
            chosen = next((c for c in candidates if passes(c, settings)), None)
            nodes.append({
                "parent": path, "depth": depth, "fit_size": len(fit), "val_size": len(val),
                "selected": public_candidate(chosen) if chosen else None,
                "candidates": [public_candidate(c) for c in candidates],
            })
            if chosen is None:
                continue
            accepted.append(chosen)
            for child in range(chosen["k"]):
                child_fit = fit[chosen["labels"] == child]
                child_val = val[chosen["val_labels"] == child]
                child_path = path + [child]
                for i in child_fit:
                    paths[data["items"][i]] = {"path": child_path, "depth": depth}
                queue.append((child_path, child_fit, child_val))
        summary.append({
            "depth": depth, "parents": len(groups), "tested_splits": sum(bool(g[3]) for g in groups),
            "passed": len(accepted),
            "items_split": int(sum(len(g[1]) for g in groups if any(n["selected"] for n in nodes
                                                                      if n["parent"] == g[0] and n["depth"] == depth))),
            **{key: float(np.mean([c[key] for c in accepted])) if accepted else None for key in ("Q_B", "R")},
        })
    write(out / "tree.json", {"nodes": nodes, "source": "warm train U1/U2 only"})
    write(out / "item_paths.json", paths)
    write(out / "teacher_summary.json", {
        "by_depth": summary, "fit_item_depth_counts": dict(Counter(p["depth"] for p in paths.values())),
        "train_event_counts": {group: int(mat.nnz) for group, mat in (("U1", u1), ("U2", u2))},
    })
