import numpy as np
import torch
from torch.nn import functional as F
from .clip import CLIPMatcher
from .base import as_image, local_checkpoint


class SigLIPMatcher(CLIPMatcher):
    name = "siglip"
    checkpoint = "google/siglip-base-patch16-224"
    score_kind = "pair_logit"

    def load(self):
        if self.model is None:
            from transformers import AutoProcessor, SiglipModel
            self.processor = AutoProcessor.from_pretrained(local_checkpoint(self.checkpoint))
            self.model = SiglipModel.from_pretrained(local_checkpoint(self.checkpoint)).to(self.device).eval()
            self._parameter_count = sum(p.numel() for p in self.model.parameters())
        return self

    def _encode_images(self, images):
        values = self.processor(images=[as_image(i) for i in images], return_tensors="pt")
        with torch.inference_mode():
            result = self.model.get_image_features(pixel_values=values["pixel_values"].to(self.device))
            return F.normalize(result, dim=-1).cpu().numpy()

    def _encode_texts(self, texts):
        values = self.processor(text=texts, padding="max_length", truncation=True, max_length=64, return_tensors="pt")
        values = {key: value.to(self.device) for key, value in values.items()}
        with torch.inference_mode():
            result = self.model.get_text_features(**values)
            return F.normalize(result, dim=-1).cpu().numpy()

    def predict_batch(self, images, texts):
        self.validate(images, texts)
        if not images:
            return np.empty(0, dtype=np.float32)
        image, text = self.embeddings(images, texts)
        return (np.einsum("ij,ij->i", image, text) * float(self.model.logit_scale.exp().item())
                + float(self.model.logit_bias.item()))

    def native_probability(self, scores):
        from scipy.special import expit
        return expit(np.asarray(scores))
