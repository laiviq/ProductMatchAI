from pathlib import Path
import hashlib
import torch
from .clip import CLIPMatcher
from .base import local_checkpoint, checkpoint_revision


class CLIPLoRAMatcher(CLIPMatcher):
    name = "clip_lora"

    def __init__(self, checkpoint_dir="checkpoints/lora_best", **kwargs):
        super().__init__(**kwargs)
        self.checkpoint_dir = Path(checkpoint_dir)

    def _namespace(self):
        digest = hashlib.sha256()
        revision = checkpoint_revision(self.checkpoint, self.model)
        digest.update((self.name + self.checkpoint + revision).encode())
        for filename in ("adapter_model.safetensors", "adapter_config.json", "head.pt"):
            path = self.checkpoint_dir / filename
            if path.exists():
                with path.open("rb") as handle:
                    for block in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(block)
        return digest.hexdigest()[:20]

    def load(self):
        if self.model is None:
            if not (self.checkpoint_dir / "adapter_config.json").exists():
                raise FileNotFoundError("LoRA adapter absent: run python -m scripts.run --profile quick train")
            from transformers import CLIPModel, CLIPProcessor
            from peft import PeftModel
            self.processor = CLIPProcessor.from_pretrained(local_checkpoint(self.checkpoint))
            base = CLIPModel.from_pretrained(local_checkpoint(self.checkpoint))
            self.model = PeftModel.from_pretrained(base, str(self.checkpoint_dir)).to(self.device).eval()
            self._parameter_count = sum(p.numel() for p in self.model.parameters())
        return self
