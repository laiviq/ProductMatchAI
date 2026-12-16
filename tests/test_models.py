import numpy as np
import pytest
import torch
from PIL import Image
from transformers import CLIPConfig, CLIPModel, CLIPTextConfig, CLIPVisionConfig
from src.models.base import as_image, resolve_device
from src.models.clip import CLIPMatcher
from src.models.siglip import SigLIPMatcher
from src.models.blip import BLIPMatcher
from src.models.registry import create_matcher


def tiny_clip():
    return CLIPModel(CLIPConfig.from_text_vision_configs(
        CLIPTextConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                       projection_dim=8, num_hidden_layers=1, num_attention_heads=2,
                       max_position_embeddings=16, eos_token_id=31, bos_token_id=1),
        CLIPVisionConfig(hidden_size=16, intermediate_size=32, projection_dim=8,
                         num_hidden_layers=1, num_attention_heads=2, image_size=16, patch_size=8),
        projection_dim=8))


class TinyProcessor:
    def __call__(self, images=None, text=None, **kwargs):
        if images is not None:
            pixels = np.stack([np.asarray(i.resize((16,16)), dtype=np.float32).transpose(2,0,1)/255 for i in images])
            return {"pixel_values": torch.tensor(pixels)}
        tokens = [[1] + [(ord(c) % 28) + 2 for c in value[:10]] + [31] for value in text]
        width = max(len(row) for row in tokens)
        return {"input_ids": torch.tensor([row + [0]*(width-len(row)) for row in tokens]),
                "attention_mask": torch.tensor([[1]*len(row)+[0]*(width-len(row)) for row in tokens])}


def test_clip_aligned_batch_cache_and_single(tmp_path):
    torch.manual_seed(42)
    model = CLIPMatcher(device="cpu", cache_dir=tmp_path)
    model.model, model.processor = tiny_clip().eval(), TinyProcessor()
    images = [Image.new("RGB", (20, 20), "red"), Image.new("RGB", (20,20), "blue")]
    scores = model.predict_batch(images, ["red hat", "blue shirt"])
    assert scores.shape == (2,)
    assert np.isfinite(scores).all() and (abs(scores) <= 1).all()
    np.testing.assert_allclose(scores[0], model.predict_score(images[0], "red hat"), atol=1e-5)
    assert len(list(tmp_path.rglob("*.npy"))) == 4
    assert model.predict_batch([], []).shape == (0,)


def test_model_input_validation():
    model = create_matcher("clip", device="cpu")
    image = Image.new("RGB", (8,8))
    with pytest.raises(ValueError):
        model.predict_batch([image], [])
    with pytest.raises(ValueError):
        model.predict_batch([image], [" "])
    with pytest.raises(TypeError):
        as_image("file.jpg")
    with pytest.raises(ValueError):
        create_matcher("missing")


def test_siglip_native_probability_and_scale(tmp_path):
    model = SigLIPMatcher(device="cpu", cache_dir=tmp_path)
    class Scores:
        logit_scale = torch.tensor(np.log(2.0))
        logit_bias = torch.tensor(-1.0)
    model.model = Scores()
    model.embeddings = lambda images, texts: (np.array([[1.,0.]]), np.array([[1.,0.]]))
    score = model.predict_batch([Image.new("RGB", (2,2))], ["hat"])
    np.testing.assert_allclose(score, [1.0])
    np.testing.assert_allclose(model.native_probability([0]), [.5])
    assert CLIPMatcher(device="cpu").native_probability([.2]) is None


def test_blip_positive_class_softmax():
    model = BLIPMatcher(device="cpu")
    logits = np.array([[-2., 3.], [4., 1.]])
    model.predict_logits = lambda images, texts: logits
    np.testing.assert_allclose(model.predict_batch([None,None], ["a","b"]), [5., -3.])
    from scipy.special import softmax
    np.testing.assert_allclose(model.native_probability([5., -3.]), softmax(logits, axis=1)[:,1])


def test_missing_lora_is_explicit(tmp_path):
    with pytest.raises(FileNotFoundError):
        create_matcher("clip_lora", device="cpu", checkpoint_dir=tmp_path).load()


def test_local_checkpoint_and_revision(monkeypatch, tmp_path):
    import json
    import src.models.base as base
    monkeypatch.setattr(base, "PROJECT_ROOT", tmp_path)
    repo = "openai/clip-vit-base-patch16"
    assert base.local_checkpoint(repo) == repo
    folder = tmp_path / "checkpoints" / "pretrained" / "clip"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text('{"model_type":"clip"}')
    (folder / "provenance.json").write_text(json.dumps({"repo":repo,"revision":"abc123"}))
    assert base.local_checkpoint(repo) == str(folder)
    assert base.checkpoint_revision(repo) == "abc123"
    (folder / "provenance.json").write_text(json.dumps({"repo":"incorrect"}))
    with pytest.raises(ValueError,match="provenance"):
        base.local_checkpoint(repo)
