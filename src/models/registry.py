from .clip import CLIPMatcher
from .siglip import SigLIPMatcher
from .blip import BLIPMatcher
from .fashion_clip import FashionCLIPMatcher
from .clip_lora import CLIPLoRAMatcher

MATCHERS = {"clip": CLIPMatcher, "siglip": SigLIPMatcher, "blip": BLIPMatcher,
            "fashion_clip": FashionCLIPMatcher, "clip_lora": CLIPLoRAMatcher}


def create_matcher(name, device="auto", checkpoint_dir="checkpoints/lora_best", cache_dir="data/cache"):
    if name not in MATCHERS:
        raise ValueError(f"Unknown matcher {name!r}. Available: {', '.join(MATCHERS)}")
    options = dict(device=device, cache_dir=cache_dir)
    if name == "clip_lora":
        options["checkpoint_dir"] = checkpoint_dir
    return MATCHERS[name](**options)
