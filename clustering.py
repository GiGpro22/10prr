    # kmeans + dbscan по эмбеддингам, pca/tsne для графика
import json
from collections import Counter

import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

import config
import database
import embeddings
import sentiment


def top_words_in_cluster(texts, n=10):
    cnt = Counter()
    for t in texts:
        cnt.update(sentiment.split_words(t))
    return [w for w, _ in cnt.most_common(n)]


def make_clusters(n_clusters=5, max_rows=3000):
    df = database.load_reviews()
    if len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=config.RANDOM_STATE).reset_index(drop=True)

    emb = embeddings.load_vectors(df, use_cache=False)

    km = KMeans(n_clusters=n_clusters, random_state=config.RANDOM_STATE, n_init=10)
    km_labels = km.fit_predict(emb)

    db = DBSCAN(eps=0.5, min_samples=10, metric="cosine")
    db_labels = db.fit_predict(emb)

    pca = PCA(n_components=2, random_state=config.RANDOM_STATE)
    coords_pca = pca.fit_transform(emb)

    perp = min(30, max(5, len(df) // 100))
    tsne = TSNE(n_components=2, random_state=config.RANDOM_STATE, perplexity=perp, init="pca")
    coords_tsne = tsne.fit_transform(emb)

    df = df.copy()
    df["kmeans"] = km_labels
    df["dbscan"] = db_labels

    info = {}
    for cl in sorted(set(km_labels)):
        sub = df[df["kmeans"] == cl]
        labeled = sub[sub["sentiment"].notna()]
        pos = float(labeled["sentiment"].mean()) if len(labeled) else None
        info[str(cl)] = {
            "size": int(len(sub)),
            "top_words": top_words_in_cluster(sub["text"], 10),
            "positive_share": round(pos * 100, 1) if pos is not None else None,
            "examples": sub["text"].head(5).tolist(),
        }

    payload = {
        "n_clusters": n_clusters,
        "dbscan_n_clusters": int(len(set(db_labels)) - (1 if -1 in db_labels else 0)),
        "dbscan_noise": int((db_labels == -1).sum()),
        "kmeans_labels": [int(x) for x in km_labels],
        "dbscan_labels": [int(x) for x in db_labels],
        "pca": coords_pca.tolist(),
        "tsne": coords_tsne.tolist(),
        "texts": df["text"].str.slice(0, 160).tolist(),
        "ratings": [int(x) for x in df["rating"]],
        "cluster_info": info,
    }

    config.CLUSTERS_PATH.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"кластеры готовы: kmeans={n_clusters}, dbscan={payload['dbscan_n_clusters']}, шум={payload['dbscan_noise']}")
    return payload


def load_clusters():
    if config.CLUSTERS_PATH.exists():
        return json.loads(config.CLUSTERS_PATH.read_text(encoding="utf-8"))
    return None


if __name__ == "__main__":
    make_clusters()
