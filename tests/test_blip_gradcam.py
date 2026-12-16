import numpy as np
import pytest
import torch
from PIL import Image
from transformers import BlipConfig, BlipTextConfig, BlipVisionConfig, BlipForImageTextRetrieval
from src.models.blip import BLIPMatcher
from src.explainability.blip_gradcam import explain_blip


class Tokenizer:
    all_special_ids = [0,1,2]
    vocab = {"red":4, "hat":5, "blue":6}
    def __call__(self, value, add_special_tokens=False):
        return {"input_ids": [self.vocab.get(word,7) for word in value.split()]}
    def convert_ids_to_tokens(self, ids):
        inverse = {value:key for key,value in self.vocab.items()}
        return [inverse.get(value, "[special]") for value in ids]


class Processor:
    tokenizer = Tokenizer()
    def __call__(self, images, text, **kwargs):
        image = torch.tensor(np.asarray(images[0].resize((16,16)), dtype=np.float32).transpose(2,0,1)/255)[None]
        ids = [1] + self.tokenizer(text[0])["input_ids"] + [2]
        return {"pixel_values":image,"input_ids":torch.tensor([ids]),"attention_mask":torch.ones(1,len(ids),dtype=torch.long)}


def matcher():
    torch.manual_seed(8)
    config = BlipConfig.from_text_vision_configs(
        BlipTextConfig(vocab_size=16, hidden_size=16, encoder_hidden_size=16,
                       intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
                       max_position_embeddings=16, is_decoder=True, bos_token_id=1,
                       eos_token_id=2, pad_token_id=0),
        BlipVisionConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, image_size=16, patch_size=8),
        image_text_hidden_size=8)
    value = BLIPMatcher(device="cpu", cache_dir=None)
    value.model = BlipForImageTextRetrieval(config).eval()
    value.processor = Processor()
    return value


def test_real_blip_cross_attention_gradient_and_word():
    value = matcher()
    image = Image.new("RGB", (20,24), "red")
    result = explain_blip(value, image, "red hat")
    assert result["heatmap"].shape == (2,2)
    assert result["overlay"].size == image.size
    assert np.isfinite(result["heatmap"]).all()
    assert result["gradient_l1"] > 0
    assert result["tokens"] == ["red","hat"]
    np.testing.assert_allclose(result["base_score"], value.predict_score(image,"red hat"), atol=1e-6)
    with torch.inference_mode():
        word = explain_blip(value,image,"red hat",word="red")
    assert word["tokens"] == ["red"]
    assert word["gradient_l1"] > 0
    assert len(value.model.text_encoder.encoder.layer[0].crossattention.self._forward_hooks) == 0
    assert not value.model.training
    assert all(parameter.grad is None for parameter in value.model.parameters())
    with pytest.raises(ValueError,match="absent"):
        explain_blip(value,image,"red hat",word="blue")
