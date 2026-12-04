import torch
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from app.training.attention import sdpa_attention_no_gqa


class _Attn(torch.nn.Module):
    num_key_value_groups = 2
    is_causal = True


def test_same_output_as_transformers_sdpa_with_gqa():
    torch.manual_seed(0)
    q = torch.randn(3, 4, 17, 8)  # 4 query heads
    k = torch.randn(3, 2, 17, 8)  # 2 KV heads
    v = torch.randn(3, 2, 17, 8)
    mod = _Attn()
    ref, _ = sdpa_attention_forward(mod, q, k, v, None, scaling=0.3)
    out, _ = sdpa_attention_no_gqa(mod, q, k, v, None, scaling=0.3)
    assert out.shape == ref.shape == (3, 17, 4, 8)
    torch.testing.assert_close(out, ref)


def test_same_output_with_mask():
    torch.manual_seed(1)
    q, k, v = torch.randn(2, 4, 9, 8), torch.randn(2, 2, 9, 8), torch.randn(2, 2, 9, 8)
    mask = torch.ones(9, 9, dtype=torch.bool).tril()[None, None].expand(2, 1, 9, 9).clone()
    mask[1, :, :, 6:] = False
    mask[1, :, 6:, 0] = True
    mod = _Attn()
    ref, _ = sdpa_attention_forward(mod, q, k, v, mask)
    out, _ = sdpa_attention_no_gqa(mod, q, k, v, mask)
    torch.testing.assert_close(out, ref)
