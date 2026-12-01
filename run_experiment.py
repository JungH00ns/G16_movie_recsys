"""G16 MovieLens 100K top-10 movie recommendation experiment.

Algorithms (SCE331 course list):
  1. Item-based collaborative filtering  (Recommender Systems)
  2. k-means user clustering            (Clustering)
  3. Apriori association rules           (Frequent Itemsets and Association Rules)
Baseline: popularity (most positively rated movies in training data).

Usage:  python run_experiment.py
Writes results/ and figures/.
"""
import io
import json
import time
import urllib.request
import zipfile
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import logging; logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams["font.family"] = ["AppleGothic", "Malgun Gothic", "NanumGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 42
K = 10                 # top-K recommendations
POS = 4                # rating >= 4 is a "liked" (relevant) movie
TEST_FRAC = 0.2
KMEANS_GRID = [5, 10, 20, 30, 50]
SUPPORT_GRID = [0.05, 0.08, 0.10, 0.15, 0.20]

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "ml-100k"
RES = ROOT / "results"
FIG = ROOT / "figures"
URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"


# ---------------------------------------------------------------- data
def load_data():
    if not (DATA / "u.data").exists():
        print("Downloading MovieLens 100K ...")
        raw = urllib.request.urlopen(URL).read()
        zipfile.ZipFile(io.BytesIO(raw)).extractall(DATA.parent)
    r = pd.read_csv(DATA / "u.data", sep="\t", names=["user", "item", "rating", "ts"])
    r["user"] -= 1
    r["item"] -= 1
    return r


def split(df, frac, seed):
    """Per-user random hold-out: `frac` of each user's ratings go to the second part."""
    rng = np.random.default_rng(seed)
    mask = np.zeros(len(df), dtype=bool)
    for _, idx in df.groupby("user").indices.items():
        n = max(1, int(round(len(idx) * frac)))
        mask[rng.choice(idx, n, replace=False)] = True
    return df[~mask], df[mask]


def matrix(df, n_users, n_items):
    m = np.zeros((n_users, n_items))
    m[df.user.values, df.item.values] = df.rating.values
    return m


# ---------------------------------------------------------------- recommenders
# Each returns a (n_users x n_items) score matrix; seen items are masked later.
def popularity(R):
    pop = (R >= POS).sum(0).astype(float)
    return np.tile(pop, (R.shape[0], 1))


def item_cf(R):
    """Item-based CF: score(u,i) = sum_j r_uj * cos(i,j)."""
    X = normalize(R, axis=0)            # unit-norm item columns
    S = X.T @ X                         # item-item cosine similarity
    np.fill_diagonal(S, 0)
    return R @ S


def kmeans_rec(R, k):
    """Cluster users on their (L2-normalised) rating vectors; recommend items
    liked most often inside the user's cluster."""
    X = normalize(R, axis=1)
    labels = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(X)
    liked = (R >= POS).astype(float)
    scores = np.zeros_like(R)
    for c in range(k):
        members = labels == c
        scores[members] = liked[members].sum(0)
    return scores, labels


def apriori_rec(R, min_support, fallback):
    """Baskets = each user's liked movies in training data. Mine frequent pairs
    with Apriori, keep rules A->B, and score B by summing confidence of rules
    whose antecedent the user liked. Users with no firing rule (or <K items)
    are filled with the popularity score (scaled below every rule score)."""
    liked = R >= POS
    basket = pd.DataFrame(liked)
    freq = apriori(basket, min_support=min_support, use_colnames=True, max_len=2)
    rules = association_rules(freq, metric="confidence", min_threshold=0.0)
    rules = rules[(rules.antecedents.apply(len) == 1) & (rules.consequents.apply(len) == 1)]
    C = np.zeros((R.shape[1], R.shape[1]))
    for a, c, conf in zip(rules.antecedents, rules.consequents, rules.confidence):
        C[next(iter(a)), next(iter(c))] = conf
    rule_scores = liked.astype(float) @ C
    fb = fallback / (fallback.max() + 1) * 1e-3  # always smaller than any rule score
    return rule_scores + fb, len(rules), ((rule_scores > 0) & (R == 0)).sum(1)


# ---------------------------------------------------------------- evaluation
def evaluate(scores, R_train, test, users=None):
    scores = scores.copy()
    scores[R_train > 0] = -np.inf                    # never recommend seen movies
    top = np.argsort(-scores, axis=1)[:, :K]
    rel = test[test.rating >= POS].groupby("user").item.apply(set)
    disc = 1 / np.log2(np.arange(2, K + 2))
    rows = []
    for u, items in rel.items():
        if users is not None and u not in users:
            continue
        hits = np.array([i in items for i in top[u]], dtype=float)
        idcg = disc[: min(len(items), K)].sum()
        rows.append((u, hits.sum() / K, hits.sum() / len(items), (hits * disc).sum() / idcg))
    m = pd.DataFrame(rows, columns=["user", "precision", "recall", "ndcg"]).set_index("user")
    coverage = len(np.unique(top[m.index])) / R_train.shape[1]
    return m, coverage


def summary(m, cov):
    return {f"Precision@{K}": m.precision.mean(), f"Recall@{K}": m.recall.mean(),
            f"NDCG@{K}": m.ndcg.mean(), "Coverage": cov}


# ---------------------------------------------------------------- main
def main():
    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    r = load_data()
    nU, nI = r.user.nunique(), r.item.nunique()
    train, test = split(r, TEST_FRAC, SEED)
    sub_train, val = split(train, TEST_FRAC, SEED + 1)   # validation for tuning only
    R, Rs = matrix(train, nU, nI), matrix(sub_train, nU, nI)

    stats = {"ratings": len(r), "users": nU, "items": nI,
             "density": len(r) / (nU * nI), "train": len(train), "test": len(test),
             "positive_ratio": float((r.rating >= POS).mean()),
             "rating_counts": r.rating.value_counts().sort_index().to_dict()}
    print("Data:", stats)

    # ---- hyper-parameter tuning on validation split (test set untouched)
    tune = {"kmeans": {}, "apriori": {}}
    for k in KMEANS_GRID:
        m, _ = evaluate(kmeans_rec(Rs, k)[0], Rs, val)
        tune["kmeans"][k] = m.precision.mean()
    pop_s = popularity(Rs)
    for s in SUPPORT_GRID:
        m, _ = evaluate(apriori_rec(Rs, s, pop_s)[0], Rs, val)
        tune["apriori"][s] = m.precision.mean()
    best_k = max(tune["kmeans"], key=tune["kmeans"].get)
    best_s = max(tune["apriori"], key=tune["apriori"].get)
    print("Tuning:", tune, "-> k =", best_k, "min_support =", best_s)

    # ---- final run on full train, evaluate on test
    pop = popularity(R)
    runs, times = {}, {}
    t = time.time(); runs["Popularity (baseline)"] = pop; times["Popularity (baseline)"] = time.time() - t
    t = time.time(); runs["Item-based CF"] = item_cf(R); times["Item-based CF"] = time.time() - t
    t = time.time(); runs["k-means clustering"], labels = kmeans_rec(R, best_k); times["k-means clustering"] = time.time() - t
    t = time.time(); runs["Apriori rules"], n_rules, fired = apriori_rec(R, best_s, pop); times["Apriori rules"] = time.time() - t

    results, per_user = {}, {}
    for name, s in runs.items():
        m, cov = evaluate(s, R, test)
        results[name] = summary(m, cov) | {"Time(s)": times[name]}
        per_user[name] = m
    table = pd.DataFrame(results).T
    print(table.round(4))
    table.round(4).to_csv(RES / "metrics.csv")

    # ---- analysis by user activity (number of training ratings)
    n_train = (R > 0).sum(1)
    groups = pd.cut(pd.Series(n_train), [0, 30, 100, 10_000], labels=["적음(1-30)", "보통(31-100)", "많음(101+)"])
    grp = pd.DataFrame({name: m.precision.groupby(groups[m.index].values, observed=True).mean()
                        for name, m in per_user.items()})
    grp["사용자 수"] = pd.Series(groups[per_user["Item-based CF"].index].values).value_counts()
    grp.round(4).to_csv(RES / "by_activity.csv")
    print(grp.round(4))

    # ---- qualitative example: one light user (first evaluated user with 20-30 train ratings)
    titles = pd.read_csv(DATA / "u.item", sep="|", header=None, encoding="latin-1", usecols=[0, 1])
    titles = dict(zip(titles[0] - 1, titles[1]))
    rel = test[test.rating >= POS].groupby("user").item.apply(set)
    u = next(u for u in per_user["Item-based CF"].index if 20 <= n_train[u] <= 30)
    liked = train[(train.user == u) & (train.rating >= POS)].sort_values("rating", ascending=False).item[:5]
    lines = [f"user {u + 1}: train ratings={n_train[u]}, relevant test movies={len(rel[u])}",
             "liked in train: " + "; ".join(titles[i] for i in liked)]
    for name, s in runs.items():
        s = s.copy(); s[R > 0] = -np.inf
        top = np.argsort(-s[u])[:5]
        lines.append(f"{name}: " + "; ".join(("[HIT] " if i in rel[u] else "") + titles[i] for i in top))
    (RES / "example_user.txt").write_text("\n".join(lines))
    print("\n".join(lines))

    extra = {"best_k": best_k, "best_min_support": best_s, "n_rules": int(n_rules),
             "users_with_rule": int((fired > 0).sum()),
             "users_with_10plus_rule_items": int((fired >= K).sum()),
             "cluster_sizes": np.bincount(labels).tolist(),
             "eval_users": int(len(per_user["Item-based CF"])), "tuning": tune, "data": stats}
    (RES / "summary.json").write_text(json.dumps(extra, indent=2, ensure_ascii=False, default=str))

    # ---- figures
    fig, ax = plt.subplots(figsize=(8, 4))
    table[[f"Precision@{K}", f"Recall@{K}", f"NDCG@{K}"]].plot.bar(ax=ax, rot=0)
    ax.set_title("알고리즘별 Top-10 추천 성능 (MovieLens 100K, test set)")
    ax.set_ylabel("점수")
    fig.tight_layout(); fig.savefig(FIG / "metrics.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    grp.drop(columns="사용자 수").plot.bar(ax=ax, rot=0)
    ax.set_title(f"사용자 활동량(학습 평점 수)별 Precision@{K}")
    ax.set_xlabel("사용자 그룹"); ax.set_ylabel(f"Precision@{K}")
    fig.tight_layout(); fig.savefig(FIG / "by_activity.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    axes[0].plot(list(tune["kmeans"]), list(tune["kmeans"].values()), "o-")
    axes[0].set_title("k-means: 군집 수 k 선택 (validation)"); axes[0].set_xlabel("k")
    axes[0].set_ylabel(f"Precision@{K}")
    axes[1].plot(list(tune["apriori"]), list(tune["apriori"].values()), "o-", color="C3")
    axes[1].set_title("Apriori: min_support 선택 (validation)"); axes[1].set_xlabel("min_support")
    fig.tight_layout(); fig.savefig(FIG / "tuning.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    r.rating.value_counts().sort_index().plot.bar(ax=ax, rot=0, color="C0")
    ax.set_title("평점 분포 (전체 100,000개)"); ax.set_xlabel("평점"); ax.set_ylabel("개수")
    fig.tight_layout(); fig.savefig(FIG / "rating_dist.png", dpi=150); plt.close(fig)
    print("Done. See results/ and figures/.")


if __name__ == "__main__":
    main()
