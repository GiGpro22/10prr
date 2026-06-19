# эмбеддинги через sentence-transformers, кэш в файл
import numpy as np

import config

_sbert = None


def load_sbert():
    global _sbert
    if _sbert is None:
        from sentence_transformers import SentenceTransformer
        _sbert = SentenceTransformer(config.SBERT_MODEL)
    return _sbert


def to_vectors(texts, batch_size=64):
    model = load_sbert()
    return model.encode(
        list(texts),
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )


def load_vectors(df, id_col="id", text_col="text", use_cache=True):
    ids = df[id_col].values.astype(str)

    if use_cache and config.EMBEDDINGS_CACHE.exists() and config.EMBEDDINGS_IDS.exists():
        cached = np.load(config.EMBEDDINGS_IDS, allow_pickle=True).astype(str)
        if len(cached) == len(ids) and (cached == ids).all():
            return np.load(config.EMBEDDINGS_CACHE)

    emb = to_vectors(df[text_col].values)
    if use_cache:
        np.save(config.EMBEDDINGS_CACHE, emb)
        np.save(config.EMBEDDINGS_IDS, ids)
    return emb
