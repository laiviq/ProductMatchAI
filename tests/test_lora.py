import copy
import numpy as np
import torch
from peft import PeftModel
from transformers import CLIPConfig, CLIPModel, CLIPTextConfig, CLIPVisionConfig
from src.training.lora import attach_lora, MatchingHead


def test_real_adapter_updates_save_reload(tmp_path):
    torch.manual_seed(42)
    config = CLIPConfig.from_text_vision_configs(
        CLIPTextConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                       num_attention_heads=2, max_position_embeddings=8, eos_token_id=31),
        CLIPVisionConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, image_size=16, patch_size=8), projection_dim=8)
    base = CLIPModel(config)
    pristine = copy.deepcopy(base.state_dict())
    model, targets = attach_lora(base, rank=2, alpha=4, dropout=0)
    assert len(targets) == 4
    assert all("lora_" in name for name,p in model.named_parameters() if p.requires_grad)
    head = MatchingHead()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad] + list(head.parameters()), lr=.01)
    before = {name:p.detach().clone() for name,p in model.named_parameters() if p.requires_grad}
    image = torch.randn(2,3,16,16)
    tokens = torch.tensor([[1,4,31], [1,8,31]])
    result = model(pixel_values=image, input_ids=tokens)
    logits = head((result.image_embeds * result.text_embeds).sum(-1))
    torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor([0.,1.])).backward()
    optimizer.step()
    assert any(not torch.equal(p, before[name]) for name,p in model.named_parameters() if name in before)
    model.save_pretrained(tmp_path)
    reloaded_base = CLIPModel(config)
    reloaded_base.load_state_dict(pristine)
    loaded = PeftModel.from_pretrained(reloaded_base, tmp_path).eval()
    model.eval()
    with torch.no_grad():
        a = model(pixel_values=image, input_ids=tokens).logits_per_image
        b = loaded(pixel_values=image, input_ids=tokens).logits_per_image
    torch.testing.assert_close(a,b)
