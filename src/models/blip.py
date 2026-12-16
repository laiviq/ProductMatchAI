import numpy as np
import torch
from .base import ImageTextMatcher, as_image, local_checkpoint


class BLIPMatcher(ImageTextMatcher):
    name = "blip"
    checkpoint = "Salesforce/blip-itm-base-coco"
    score_kind = "positive_minus_negative_itm_logit"
    positive_class_index = 1

    def load(self):
        if self.model is None:
            from transformers import BlipForImageTextRetrieval, BlipProcessor
            self.processor = BlipProcessor.from_pretrained(local_checkpoint(self.checkpoint))
            self.model = BlipForImageTextRetrieval.from_pretrained(local_checkpoint(self.checkpoint)).to(self.device).eval()
            if self.model.itm_head.out_features != 2:
                raise RuntimeError("BLIP ITM head must return exactly two logits")
            self._parameter_count = sum(p.numel() for p in self.model.parameters())
        return self

    def predict_logits(self, images, texts):
        self.validate(images, texts)
        if not images:
            return np.empty((0, 2), dtype=np.float32)
        self.load()
        values = self.processor(images=[as_image(i) for i in images], text=texts,
                                padding=True, truncation=True, max_length=35, return_tensors="pt")
        values = {key: value.to(self.device) for key, value in values.items()}
        with torch.inference_mode():
            result = self.model(**values, use_itm_head=True).itm_score
        if result.shape != (len(images), 2):
            raise RuntimeError(f"Unexpected BLIP ITM tensor shape: {tuple(result.shape)}")
        return result.float().cpu().numpy()

    def predict_batch(self, images, texts):
        logits = self.predict_logits(images, texts)
        return logits[:, 1] - logits[:, 0]

    def native_probability(self, scores):
        
        from scipy.special import expit
        return expit(np.asarray(scores))
