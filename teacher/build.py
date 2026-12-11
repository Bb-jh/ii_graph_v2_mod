"""Build breadth-first RCH splits so Holm correction sees a whole depth."""
from collections import Counter

import numpy as np
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import normalize

from scripts._stage import read, write
from teacher.modularity import modularity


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


def ce(probs, labels):
    return float(-np.log(np.maximum(probs[np.arange(len(labels)), labels], np.finfo(float).tiny)).mean())


def holm(candidates):
    ordered = sorted(candidates, key=lambda candidate: candidate["p"])
    prior = 0.0
    for position, candidate in enumerate(ordered):
        prior = max(prior, candidate["p"] * (len(ordered) - position))
        candidate["p_holm"] = min(prior, 1.0)


def classifier(cfg, seed):
    return LogisticRegression(C=cfg["logistic_c"], max_iter=cfg["logistic_iterations"], random_state=seed)


def oof(features, labels, cfg, seed):
    folds = StratifiedKFold(n_splits=cfg["folds"], shuffle=True, random_state=seed)
    return cross_val_predict(classifier(cfg, seed), features, labels, cv=folds, method="predict_proba")


def centroids(vectors, labels, k):
    return normalize(np.stack([vectors[labels == child].mean(axis=0) for child in range(k)]))


def candidate_splits(fit, val, u1, u2, features, cfg, rng, fit_graph):
    seed = int(rng.integers(2**31))
    behavior = u1[:, fit]
    rank = min(cfg["rank"], len(fit) - 1, behavior.shape[0] - 1)
    if rank < cfg["min_clusters"] or not behavior.nnz or not len(val):
        return []
    svd = TruncatedSVD(n_components=rank, random_state=seed)
    fit_vectors = normalize(svd.fit_transform(behavior.T))
    val_behavior = u1[:, val].T
    supported = np.asarray(val_behavior.getnnz(axis=1) > 0)
    # Unsupported validation items cannot receive a behavior-derived label.
    if not supported.any():
        return []
    val_vectors = normalize(svd.transform(val_behavior[supported]))
    max_k = min(cfg["max_clusters"], len(fit) // cfg["min_size"], rank - 1)
    if max_k < cfg["min_clusters"]:
        return []
    choices = np.arange(cfg["min_clusters"], max_k + 1)
    singular = svd.singular_values_
    k = int(choices[np.argmax(singular[choices - 1] - singular[choices])])
    initial = KMeans(n_clusters=k, n_init=cfg["kmeans_n_init"], random_state=seed).fit_predict(fit_vectors)
    minimum = max(cfg["min_size"], cfg["folds"])
    if np.bincount(initial, minlength=k).min() < minimum:
        return []
    heldout_graph = edges(u2[:, fit])
    if not len(heldout_graph[0]) or not len(fit_graph[0]):
        return []
    results = []
    for weight in sorted(cfg["lambdas"]):
        labels = initial.copy()
        probs = oof(features[fit], labels, cfg, seed)
        objective = score(labels, fit_graph, k) - weight * ce(probs, labels)
        for _ in range(cfg["iterations"]):
            similarities = fit_vectors @ centroids(fit_vectors, labels, k).T
            refined = (similarities + weight * np.log(np.maximum(probs, np.finfo(float).tiny))).argmax(axis=1)
            if np.array_equal(refined, labels) or np.bincount(refined, minlength=k).min() < minimum:
                break
            new_probs = oof(features[fit], refined, cfg, seed)
            new_objective = score(refined, fit_graph, k) - weight * ce(new_probs, refined)
            if new_objective <= objective:
                break
            labels, probs, objective = refined, new_probs, new_objective

        centers = centroids(fit_vectors, labels, k)
        supported_labels = (val_vectors @ centers.T).argmax(axis=1)
        val_labels = np.full(len(val), -1, dtype=int)
        val_labels[supported] = supported_labels
        model = classifier(cfg, seed).fit(features[fit], labels)
        ce_content = ce(model.predict_proba(features[val[supported]]), supported_labels)
        prior = np.bincount(labels, minlength=k) / len(labels)
        ce_prior = float(-np.log(prior[supported_labels]).mean())
        q = score(labels, heldout_graph, k)
        null_count = sum(score(rng.permutation(labels), heldout_graph, k) >= q for _ in range(cfg["permutations"]))
        results.append({
            "k": k, "lambda": weight, "Q_B_U1": score(labels, fit_graph, k), "Q_B": q,
            "p": (1 + null_count) / (1 + cfg["permutations"]),
            "R": (ce_prior - ce_content) / ce_prior, "CE_prior": ce_prior,
            "CE_content": ce_content, "val_supported": int(supported.sum()),
            "objective": objective, "labels": labels, "val_labels": val_labels,
        })
    return results


def public_candidate(candidate):
    return {key: value for key, value in candidate.items() if key not in ("labels", "val_labels")}


def execute(cfg, out, device):
    data = read(out / "events.json")
    with np.load(out / "content.npz") as content:
        features = np.concatenate((content["text"], content["image"]), axis=1)
    settings = cfg["teacher"]
    rng = np.random.default_rng(cfg["seed"])
    u1 = matrix(data["train"], data["U1"], len(features))
    u2 = matrix(data["train"], data["U2"], len(features))
    paths = {data["items"][i]: {"path": [], "depth": 0} for i in data["fit"]}
    queue = [([], np.array(data["fit"], dtype=int), np.array(data["item_val"], dtype=int))]
    nodes, summary = [], []
    for depth in range(1, settings["depth"] + 1):
        if not queue:
            break
        groups = [
            (path, fit, val, candidate_splits(fit, val, u1, u2, features, settings, rng, edges(u1[:, fit])))
            for path, fit, val in queue
        ]
        holm([candidate for _, _, _, candidates in groups for candidate in candidates])
        queue = []
        accepted = []
        for path, fit, val, candidates in groups:
            chosen = next((c for c in candidates if c["p_holm"] <= settings["alpha"] and c["R"] > 0), None)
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
            **{key: float(np.mean([c[key] for c in accepted])) if accepted else None for key in ("Q_B", "R")},
        })
    write(out / "tree.json", {"nodes": nodes, "source": "warm train U1/U2 only"})
    write(out / "item_paths.json", paths)
    write(out / "teacher_summary.json", {
        "by_depth": summary, "fit_item_depth_counts": dict(Counter(p["depth"] for p in paths.values())),
        "train_event_counts": {group: int(mat.nnz) for group, mat in (("U1", u1), ("U2", u2))},
    })
