"""Node2Vec embeddings for the train-only POI transition graph."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


def load_or_train_node2vec(data, dim: int, seed: int) -> np.ndarray:
    """Train the standard p=q=1 Node2Vec walk/SkipGram variant, then cache it."""
    graph = np.asarray(data.transition > 0, dtype=np.uint8)
    np.fill_diagonal(graph, 0)
    graph = np.maximum(graph, graph.T)
    digest = hashlib.sha256(graph.tobytes()).hexdigest()[:12]
    cache = Path(data.root) / f"node2vec_p1_q1_d{dim}_s{seed}_{digest}.npy"
    if cache.is_file():
        embeddings = np.load(cache)
        if embeddings.shape == (graph.shape[0], dim):
            return embeddings.astype(np.float32, copy=False)

    try:
        from gensim.models import Word2Vec
    except ImportError as exc:
        raise RuntimeError("Node2Vec ablation requires gensim==4.3.3; install poi_experiments/requirements-poi-runtime.txt") from exc

    neighbors = [np.flatnonzero(graph[node]).tolist() for node in range(graph.shape[0])]
    rng = np.random.default_rng(seed)
    walks: list[list[str]] = []
    for _ in range(10):
        for start in rng.permutation(graph.shape[0]).tolist():
            walk = [int(start)]
            while len(walk) < 20 and neighbors[walk[-1]]:
                walk.append(int(rng.choice(neighbors[walk[-1]])))
            walks.append([str(node) for node in walk])

    model = Word2Vec(
        sentences=walks,
        vector_size=dim,
        window=5,
        min_count=0,
        sg=1,
        hs=0,
        negative=5,
        workers=1,
        epochs=5,
        seed=seed,
    )
    embeddings = np.stack([model.wv[str(node)] for node in range(graph.shape[0])]).astype(np.float32)
    np.save(cache, embeddings)
    return embeddings
