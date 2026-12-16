from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.models.clip import CLIPMatcher
from src.models.base import checkpoint_revision, synchronize
from src.utils.runtime import ROOT, read_image, save_json


FEATURE_DEFINITION = "concatenate(image_embedding * text_embedding, abs(image_embedding - text_embedding), cosine_similarity)"


def matching_features(image_embeddings, text_embeddings):
    
    image = np.asarray(image_embeddings, dtype=np.float32)
    text = np.asarray(text_embeddings, dtype=np.float32)
    if image.ndim != 2 or text.ndim != 2 or image.shape != text.shape or image.shape[1] == 0:
        raise ValueError("Embeddings must be aligned nonzero-width (N,D) arrays")
    if not np.isfinite(image).all() or not np.isfinite(text).all():
        raise ValueError("Embedding features contain nonfinite values")
    product = image * text
    return np.concatenate([product, np.abs(image - text), product.sum(axis=1, keepdims=True)], axis=1)


def _extract(matcher, frame, batch_size):
    arrays = []
    elapsed = 0.0
    for start in range(0, len(frame), batch_size):
        batch = frame.iloc[start:start + batch_size]
        images = [read_image(ROOT / path) for path in batch.image_path]
        synchronize(matcher.device)
        began = time.perf_counter()
        image, text = matcher.embeddings(images, batch.text.tolist())
        arrays.append(matching_features(image, text))
        synchronize(matcher.device)
        elapsed += time.perf_counter() - began
    if not arrays:
        raise ValueError("Cannot extract features from an empty manifest")
    return np.concatenate(arrays), elapsed


def train_frozen_head(config: dict) -> dict:
    
    from src.evaluation.pipeline import manifests, persist, persist_external
    from scipy.special import expit

    frames = manifests()
    train, validation, test = (frames[name] for name in ("train", "validation", "test"))
    for first, second in ((train, validation), (train, test), (validation, test)):
        if set(first.product_id) & set(second.product_id):
            raise ValueError("Frozen-head training detected product leakage between splits")
    if set(train.label.unique()) != {0, 1}:
        raise ValueError("Frozen-head training needs both binary classes")
    batch_size = int(config.get("frozen_head", {}).get("batch_size", 8))
    if batch_size < 1:
        raise ValueError("Frozen-head batch_size must be positive")
    matcher = CLIPMatcher(device=config.get("device", "auto"))
    began = time.perf_counter()
    matcher.load()
    synchronize(matcher.device)
    load_seconds = time.perf_counter() - began
    for parameter in matcher.model.parameters():
        parameter.requires_grad_(False)
    try:
        first = validation.iloc[0]
        image = read_image(ROOT / first.image_path)
        synchronize(matcher.device)
        began = time.perf_counter()
        matcher.predict_score(image, first.text)
        synchronize(matcher.device)
        first_seconds = time.perf_counter() - began
        features = {}
        features["train"], train_feature_seconds = _extract(matcher, train, batch_size)
        features["validation"], _ = _extract(matcher, validation, batch_size)
        disk_cache = matcher.cache_dir
        try:
            matcher.cache_dir = None
            features["test"], test_feature_seconds = _extract(matcher, test, batch_size)
        finally:
            matcher.cache_dir = disk_cache
        hc=config.get('frozen_head',{})
        classifier = make_pipeline(StandardScaler(), LogisticRegression(C=float(hc.get('C',1.)), random_state=int(hc.get('seed',42)), max_iter=int(hc.get('max_iter',1000))))
        began = time.perf_counter()
        classifier.fit(features["train"], train.label.to_numpy())
        fit_seconds = time.perf_counter() - began
        scores = {"validation": classifier.decision_function(features["validation"])}
        began = time.perf_counter()
        scores["test"] = classifier.decision_function(features["test"])
        head_seconds = time.perf_counter() - began
        
        _extract(matcher, test, batch_size)
        cached_features, cached_seconds = _extract(matcher, test, batch_size)
        began = time.perf_counter()
        cached_scores = classifier.decision_function(cached_features)
        cached_seconds += time.perf_counter() - began
        if not np.allclose(cached_scores, scores["test"], atol=1e-4, rtol=1e-4):
            raise AssertionError("Frozen-head cached and uncached inference disagree")
        trainable_parameters = int(classifier[-1].coef_.size + classifier[-1].intercept_.size)
        frozen_parameters = int(matcher.parameter_count)
        elapsed_test = test_feature_seconds + head_seconds
        timing = {"parameters": frozen_parameters + trainable_parameters,
                  "frozen_parameters": frozen_parameters, "trainable_parameters": trainable_parameters,
                  "device": str(matcher.device), "batch_size": batch_size, "warmup_pairs": 1,
                  "latency_ms": elapsed_test / len(test) * 1000,
                  "throughput": len(test) / max(elapsed_test, 1e-9),
                  "cold_start_s": load_seconds + first_seconds, "load_seconds": load_seconds,
                  "cached_latency_ms": cached_seconds / len(test) * 1000,
                  "head_fit_seconds": fit_seconds,
                  "train_feature_extraction_seconds": train_feature_seconds,
                  "feature_dimension": int(features["train"].shape[1]),
                  "timing_scope": "CLIP encoders and preprocessing plus logistic head; image decoding excluded; latency_ms disables embedding cache; cached_latency_ms uses explicitly primed disk cache"}
        import psutil
        timing["process_rss_mb"] = psutil.Process().memory_info().rss / 2**20
        definition = {"name": "frozen_head", "encoder": matcher.checkpoint,
                      "encoder_revision": checkpoint_revision(matcher.checkpoint, matcher.model),
                      "feature_definition": FEATURE_DEFINITION,
                      "feature_dimension": int(features["train"].shape[1]),
                      "normalization": "L2-normalized CLIP image and text embeddings; StandardScaler fit on train only",
                      "classifier": "LogisticRegression", "C": 1., "seed": 42,
                      "train_pairs": len(train), "validation_pairs": len(validation), "test_pairs": len(test),
                      "trainable_parameters": trainable_parameters, "frozen_encoder_parameters": frozen_parameters,
                      "head_fit_seconds": fit_seconds,
                      "calibration": "Monotonic Platt scaling and threshold selected on validation exclusively",
                      "external_fitting": False, "raw_score": "logistic decision_function, increasing with match",
                      "converged": bool(np.max(classifier[-1].n_iter_) < classifier[-1].max_iter)}
        checkpoint_path = ROOT / "checkpoints/frozen_head.joblib"
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(classifier, checkpoint_path)
        save_json(ROOT / "checkpoints/frozen_head_definition.json", definition)
        metric = persist("frozen_head", frames, scores, timing, config, native=expit)
        external_path = ROOT / "data/processed/external.csv"
        if external_path.exists():
            external = pd.read_csv(external_path, keep_default_na=False)
            if len(external):
                external_features, _ = _extract(matcher, external, batch_size)
                external_metric = persist_external("frozen_head", external,
                    classifier.decision_function(external_features), config, native=expit)
                metric["external"] = external_metric
        print(f"DONE frozen_head: accuracy={metric['accuracy']:.4f}, mismatch F1={metric['f1']:.4f}", flush=True)
        return metric
    finally:
        matcher.unload()
