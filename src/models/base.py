from __future__ import annotations

import gc
import hashlib
import json
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOCAL_CHECKPOINT_KEYS = {
    "openai/clip-vit-base-patch16": "clip",
    "google/siglip-base-patch16-224": "siglip",
    "Salesforce/blip-itm-base-coco": "blip",
    "Marqo/marqo-fashionCLIP": "fashion_clip",
}


def local_checkpoint(repo: str) -> str:
    
    key = LOCAL_CHECKPOINT_KEYS.get(repo)
    if key is None:
        return repo
    directory = PROJECT_ROOT / "checkpoints" / "pretrained" / key
    config_name = "open_clip_config.json" if key == "fashion_clip" else "config.json"
    if not (directory / config_name).is_file():
        return repo
    provenance = directory / "provenance.json"
    if provenance.is_file():
        metadata = json.loads(provenance.read_text(encoding="utf-8"))
        if metadata.get("repo", repo) != repo:
            raise ValueError(f"Local checkpoint provenance does not match {repo}: {directory}")
    return str(directory)


def checkpoint_revision(repo: str, model=None) -> str:
    
    revision = getattr(getattr(model, "config", None), "_commit_hash", "") or ""
    if revision:
        return str(revision)
    source = local_checkpoint(repo)
    if source != repo:
        directory = Path(source)
        provenance = directory / "provenance.json"
        if provenance.is_file():
            revision = json.loads(provenance.read_text(encoding="utf-8")).get("revision", "")
            if revision:
                return str(revision)
        
        
        digest = hashlib.sha256()
        for path in sorted(directory.iterdir()):
            if path.suffix in {".json", ".bin", ".safetensors", ".pth"} and path.is_file():
                stat = path.stat()
                digest.update(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
        return "local-" + digest.hexdigest()
    return ""


def resolve_device(device: str = "auto") -> str:
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS requested but unavailable")
    return device


def as_image(image: Image.Image) -> Image.Image:
    if not isinstance(image, Image.Image):
        raise TypeError("Expected a PIL.Image image")
    return ImageOps.exif_transpose(image).convert("RGB")


def synchronize(device: str) -> None:
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    elif str(device) == "mps":
        torch.mps.synchronize()


class ImageTextMatcher(ABC):
    name = "abstract"
    checkpoint = ""
    score_kind = "raw"

    def __init__(self, device="auto", cache_dir="data/cache", **kwargs):
        self.device = resolve_device(device)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.model = None
        self.processor = None
        self._parameter_count = None

    @abstractmethod
    def load(self):
        raise NotImplementedError

    @abstractmethod
    def predict_batch(self, images, texts) -> np.ndarray:
        raise NotImplementedError

    def predict_score(self, image, text) -> float:
        return float(self.predict_batch([image], [text])[0])

    def native_probability(self, scores):
        return None

    @property
    def parameter_count(self):
        if self._parameter_count is None:
            self.load()
            self._parameter_count = sum(p.numel() for p in self.model.parameters())
        return self._parameter_count

    def unload(self):
        self.model = None
        self.processor = None
        gc.collect()
        if self.device.startswith("cuda"):
            torch.cuda.empty_cache()
        elif self.device == "mps":
            torch.mps.empty_cache()

    @staticmethod
    def validate(images, texts):
        if len(images) != len(texts):
            raise ValueError("Images and texts must contain the same number of pairs")
        for image in images:
            if not isinstance(image, Image.Image):
                raise TypeError("Every image must be PIL.Image")
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Every description must be a nonempty string")

    def _namespace(self):
        revision = checkpoint_revision(self.checkpoint, self.model)
        return hashlib.sha256((self.name + self.checkpoint + revision).encode()).hexdigest()[:20]

    def _cache_key(self, modality, item):
        if modality == "image":
            image = as_image(item)
            value = str(image.size).encode() + image.tobytes()
        else:
            value = item.encode("utf-8")
        return hashlib.sha256(value).hexdigest()

    def _cached_embeddings(self, modality, values, compute):
        
        if not values:
            return np.empty((0, 0), dtype=np.float32)
        folder = self.cache_dir / self._namespace() / modality if self.cache_dir else None
        if folder:
            folder.mkdir(parents=True, exist_ok=True)
        results = [None] * len(values)
        missing = {}
        for index, value in enumerate(values):
            key = self._cache_key(modality, value)
            path = folder / f"{key}.npy" if folder else None
            if path and path.exists():
                try:
                    results[index] = np.load(path, allow_pickle=False)
                    continue
                except (OSError, ValueError):
                    path.unlink(missing_ok=True)
            missing.setdefault(key, {"value": value, "indices": [], "path": path})["indices"].append(index)
        if missing:
            encoded = compute([item["value"] for item in missing.values()])
            encoded = np.asarray(encoded, dtype=np.float32)
            for vector, (key, item) in zip(encoded, missing.items(), strict=True):
                if item["path"]:
                    import os
                    temporary = item["path"].with_suffix(f".{os.getpid()}.tmp")
                    with temporary.open("wb") as handle:
                        np.save(handle, vector, allow_pickle=False)
                    temporary.replace(item["path"])
                for index in item["indices"]:
                    results[index] = vector
        return np.stack(results)
