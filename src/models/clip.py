from __future__ import annotations
import numpy as np
import torch
from torch.nn import functional as F
from .base import ImageTextMatcher, as_image, local_checkpoint


class CLIPMatcher(ImageTextMatcher):
    name = "clip"
    checkpoint = "openai/clip-vit-base-patch16"
    score_kind = "cosine_similarity"

    def load(self):
        if self.model is None:
            from transformers import CLIPModel, CLIPProcessor
            self.processor = CLIPProcessor.from_pretrained(local_checkpoint(self.checkpoint))
            self.model = CLIPModel.from_pretrained(local_checkpoint(self.checkpoint)).to(self.device).eval()
            self._parameter_count = sum(p.numel() for p in self.model.parameters())
        return self

    def _encode_images(self, images):
        values = self.processor(images=[as_image(i) for i in images], return_tensors="pt")
        with torch.inference_mode():
            result = self.model.get_image_features(pixel_values=values["pixel_values"].to(self.device))
            return F.normalize(result, dim=-1).cpu().numpy()

    def _encode_texts(self, texts):
        values = self.processor(text=texts, padding=True, truncation=True, max_length=77, return_tensors="pt")
        values = {key: value.to(self.device) for key, value in values.items()}
        with torch.inference_mode():
            result = self.model.get_text_features(**values)
            return F.normalize(result, dim=-1).cpu().numpy()

    def embeddings(self, images, texts):
        self.validate(images, texts)
        self.load()
        return (self._cached_embeddings("image", images, self._encode_images),
                self._cached_embeddings("text", texts, self._encode_texts))

    def predict_batch(self, images, texts):
        self.validate(images, texts)
        if not images:
            return np.empty(0, dtype=np.float32)
        image, text = self.embeddings(images, texts)
        return np.clip(np.einsum("ij,ij->i", image, text), -1, 1)
