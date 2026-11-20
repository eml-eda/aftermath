"""CPU check for campaign-compatible Phi WikiText chunk scoring."""

import torch
from torch import nn
from transformers import Phi3Config, Phi3ForCausalLM

from aftermath_kv.research.phi_testset_audit import chunk_losses


def test_chunk_loss_matches_campaign_backbone_and_head_formula():
    config = Phi3Config(
        vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
        bos_token_id=1, eos_token_id=2, pad_token_id=0,
    )
    config._attn_implementation = "sdpa"
    torch.manual_seed(13)
    model = Phi3ForCausalLM(config).eval()
    model.config.use_cache = False
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    campaign, fp32 = chunk_losses(model, ids)
    with torch.inference_mode():
        hidden = model.model(ids)[0]
        logits = model.lm_head(hidden)[:, :-1, :]
        expected = nn.CrossEntropyLoss()(
            logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1)
        )
    assert abs(campaign - float(expected)) < 1e-7
    assert abs(fp32 - float(expected)) < 1e-7
