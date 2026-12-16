from __future__ import annotations

import math
import numpy as np
import torch
from PIL import Image
from matplotlib import colormaps

from src.models.base import as_image


def _selected_tokens(tokenizer, ids, mask, word):
    if word is None:
        special = set(getattr(tokenizer, "all_special_ids", []))
        indices = [index for index, (token, valid) in enumerate(zip(ids, mask))
                   if valid and token not in special and index != 0]
        
        valid = [index for index, value in enumerate(mask) if value]
        if valid and valid[-1] in indices:
            indices.remove(valid[-1])
        if not indices:
            raise ValueError("No non-special description tokens remain after tokenization")
        return indices
    if not isinstance(word, str) or not word.strip():
        raise ValueError("word must be a nonempty string")
    query = tokenizer(word, add_special_tokens=False)["input_ids"]
    if query and isinstance(query[0], list):
        query = query[0]
    if not query:
        raise ValueError("Selected word produced no tokens")
    found = []
    for index in range(len(ids) - len(query) + 1):
        if ids[index:index + len(query)] == query and all(mask[index:index + len(query)]):
            found.extend(range(index, index + len(query)))
    if not found:
        raise ValueError("Selected word is absent from the model's truncated token sequence")
    return sorted(set(found))


@torch.inference_mode(False)
def explain_blip(matcher, image, text, word=None, block_num=6):
    
    matcher.validate([image], [text])
    matcher.load()
    model = matcher.model
    if not hasattr(model, "text_encoder") or not hasattr(model, "itm_head"):
        raise TypeError("explain_blip requires BlipForImageTextRetrieval")
    layers = model.text_encoder.encoder.layer
    
    
    layer_index = min(int(block_num), max(0, len(layers) - 2))
    if layer_index < 0:
        raise ValueError("block_num must be nonnegative")
    attention_module = layers[layer_index].crossattention.self
    
    
    capture = {}

    def save_attention(_module, _inputs, output):
        if not isinstance(output, tuple) or len(output) < 2 or not torch.is_tensor(output[1]):
            raise RuntimeError("BLIP backend did not expose cross-attention probabilities")
        attention = output[1]
        if attention.ndim != 4 or not attention.requires_grad:
            raise RuntimeError("Cross-attention is not a differentiable (B,H,T,P) tensor")
        attention.retain_grad()
        capture["attention"] = attention

    image = as_image(image)
    values = matcher.processor(images=[image], text=[text], padding=True,
                                truncation=True, max_length=35, return_tensors="pt")
    tokenizer = matcher.processor.tokenizer
    ids = values["input_ids"][0].tolist()
    mask = values.get("attention_mask", torch.ones_like(values["input_ids"]))[0].tolist()
    indices = _selected_tokens(tokenizer, ids, mask, word)
    values = {key: value.to(matcher.device) for key, value in values.items()}
    
    values["pixel_values"] = values["pixel_values"].detach().requires_grad_(True)
    was_training = model.training
    model.eval()
    hook = attention_module.register_forward_hook(save_attention)
    try:
        
        
        with torch.inference_mode(False), torch.enable_grad():
            output = model(**values, use_itm_head=True, output_attentions=True)
            if output.itm_score.shape != (1, 2):
                raise RuntimeError(f"Expected ITM logits (1,2), got {tuple(output.itm_score.shape)}")
            target = output.itm_score[0, 1] - output.itm_score[0, 0]
            attention = capture.get("attention")
            if attention is None:
                raise RuntimeError("Selected BLIP cross-attention layer was not executed")
            gradient, = torch.autograd.grad(target, attention, retain_graph=False, create_graph=False)
            
            weighted = attention.detach()[0, :, indices, 1:] * gradient.detach()[0, :, indices, 1:].clamp(min=0)
            patch_map = weighted.mean(dim=(0, 1)).float().cpu().numpy()
            patches = attention.shape[-1] - 1
            side = math.isqrt(patches)
            if side * side != patches:
                raise RuntimeError(f"Cannot infer square BLIP patch grid from {patches} visual patches")
            heatmap = patch_map.reshape(side, side)
            base_score = float(target.detach().cpu().item())
            gradient_l1 = float(gradient.detach().abs().sum().cpu().item())
    finally:
        hook.remove()
        capture.clear()
        model.train(was_training)
    maximum = float(heatmap.max())
    normalized = heatmap / maximum if maximum > 0 else np.zeros_like(heatmap)
    high = np.asarray(Image.fromarray(np.uint8(normalized * 255)).resize(image.size,
                       Image.Resampling.BILINEAR), dtype=np.float32) / 255
    color = Image.fromarray(np.uint8(colormaps["turbo"](high)[..., :3] * 255))
    overlay = Image.blend(image, color, .42)
    tokens = tokenizer.convert_ids_to_tokens(ids)
    return {"heatmap": heatmap, "overlay": overlay, "base_score": base_score,
            "method": "Gradient-weighted cross-attention (LAVIS-style Grad-CAM)",
            "target": "BLIP ITM matching logit[1] - nonmatching logit[0]",
            "layer": layer_index, "token_indices": indices,
            "tokens": [tokens[index] for index in indices], "word": word,
            "gradient_l1": gradient_l1, "positive_evidence_only": True,
            "all_zero_map": maximum <= 0}
