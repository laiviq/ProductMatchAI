import numpy as np
import torch
from .clip import CLIPMatcher
from .base import as_image, local_checkpoint
from pathlib import Path


class FashionCLIPMatcher(CLIPMatcher):
    name = "fashion_clip"
    checkpoint = "Marqo/marqo-fashionCLIP"

    def load(self):
        if self.model is None:
            import open_clip
            source = local_checkpoint(self.checkpoint)
            if source != self.checkpoint:
                directory = Path(source)
                if not any(directory.glob("*.safetensors")) and not any(directory.glob("*.bin")) and not any(directory.glob("*.pth")):
                    
                    raise FileNotFoundError(f"Local FashionCLIP config exists but pretrained weights are missing: {directory}")
                identifier = "local-dir:" + source
            else:
                identifier = "hf-hub:" + self.checkpoint
            self.model, _, self.processor = open_clip.create_model_and_transforms(identifier)
            self.tokenizer = open_clip.get_tokenizer(identifier)
            self.model = self.model.to(self.device).eval()
            self._parameter_count = sum(p.numel() for p in self.model.parameters())
        return self

    def _encode_images(self, images):
        values = torch.stack([self.processor(as_image(i)) for i in images]).to(self.device)
        with torch.inference_mode():
            return self.model.encode_image(values, normalize=True).float().cpu().numpy()

    def _encode_texts(self, texts):
        values = self.tokenizer(texts).to(self.device)
        with torch.inference_mode():
            return self.model.encode_text(values, normalize=True).float().cpu().numpy()

    def unload(self):
        super().unload()
        self.tokenizer = None
