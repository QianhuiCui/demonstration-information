import pickle

import numpy as np
import tensorflow as tf


def filter_by_ep_path(search_strings, path_key: str = "file_path"):
    def _filter(ep):
        string = ep["episode_metadata"][path_key]
        if isinstance(search_strings, list):
            bool_tensor = tf.concat(
                [tf.strings.regex_full_match(string, pattern=".*" + s + ".*") for s in search_strings], axis=0
            )
            return tf.math.reduce_all(bool_tensor)
        return tf.strings.regex_full_match(string, pattern=".*" + search_strings + ".*")

    return _filter


def filter_by_scores(score_path, attr, percentile=None, key=None):
    # Is there a nice way to XOR in python?
    assert percentile is None or key is None
    assert percentile is not None or key is not None

    with tf.io.gfile.GFile(score_path, "rb") as f:
        scores = pickle.load(f)[attr]

    if percentile is not None:
        threshold = np.percentile(np.array(list(scores.values())), percentile)
        # Keep all scores above a certain percentile
        keys = [k for k, v in scores.items() if v >= threshold]
    else:
        # Keep only a specific key.
        keys = [key]

    # A tf lookup that returns true if its in the set of keys, otherwise false.
    binary_set_lookup = tf.lookup.StaticHashTable(
        tf.lookup.KeyValueTensorInitializer(
            keys=tf.constant(keys),  # Infer dtype automaticially
            values=tf.constant(tf.ones(len(keys), dtype=tf.int32)),
        ),
        default_value=tf.constant(0, dtype=tf.int32),
    )

    def _filter(ep):
        return tf.cast(binary_set_lookup.lookup(ep["episode_metadata"][attr]), tf.bool)

    return _filter


def quality_filter(threshold):
    def _filter(ep):
        return tf.cast(ep["episode_metadata"]["quality_score"] >= threshold, tf.bool)

    return _filter


def filter_by_topk(deminf_path, k, coord_path=None, num_stages=2, attr="ep_idx"):
    """
    coord_path is None: keep top-K episodes by S_deminf
    coord_path given: keep top_(num_stages*k) episodes by S_deminf, then top-K of those by S_coord
    """
    with tf.io.gfile.GFile(deminf_path, "rb") as f:
        deminf = pickle.load(f)[attr]

    ranked = sorted(deminf, key=lambda e: deminf[e], reverse=True)
    if coord_path is None:
        keys = ranked[:k]
    else:
        with tf.io.gfile.GFile(coord_path, "rb") as f:
            coord = pickle.load(f)[attr]
        pool = ranked[: int(num_stages * k)]
        missing = [e for e in pool if e not in coord]
        assert not missing, f"{len(missing)} episodes have no S_coord score"
        keys = sorted(pool, key=lambda e: coord[e], reverse=True)[:k]

    assert len(keys) == k, f"requested top-{k} but only found {len(keys)} episodes"
    print(f"[filter_by_topk] keeping {len(keys)} episodes: {sorted(int(e) for e in keys)}")

    binary_set_lookup = tf.lookup.StaticHashTable(
        tf.lookup.KeyValueTensorInitializer(
            keys=tf.constant(keys, dtype=tf.int32),
            values=tf.ones(len(keys), dtype=tf.int32),
        ),
        default_value=tf.constant(0, dtype=tf.int32),
    )

    def _filter(ep):
        return tf.cast(binary_set_lookup.lookup(ep["episode_metadata"][attr]), tf.bool)

    return _filter


def filter_random_k(score_path, k, seed, attr="ep_idx"):
    """
    Random baseline: keep K episodes drawn uniformly (without replacement) from the same
    scored episode pool the other methods rank. Deterministic given `seed`.
    """
    with tf.io.gfile.GFile(score_path, "rb") as f:
        pool = sorted(pickle.load(f)[attr].keys())
    assert k <= len(pool), f"requested random-{k} but only {len(pool)} available"

    rng = np.random.RandomState(seed)
    keys = [pool[i] for i in rng.choice(len(pool), size=k, replace=False)]
    print(f"[filter_random_k] seed={seed} keeping {len(keys)} episodes: {sorted(int(e) for e in keys)}")

    binary_set_lookup = tf.lookup.StaticHashTable(
        tf.lookup.KeyValueTensorInitializer(
            keys=tf.constant(keys, dtype=tf.int32),
            values=tf.ones(len(keys), dtype=tf.int32),
        ),
        default_value=tf.constant(0, dtype=tf.int32),
    )

    def _filter(ep):
        return tf.cast(binary_set_lookup.lookup(ep["episode_metadata"][attr]), tf.bool)

    return _filter   
 