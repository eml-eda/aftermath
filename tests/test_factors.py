from __future__ import annotations

import pytest
import torch

from aftermath_kv.decomposition.factors import (
    FactorPair,
    apply_factor,
    factor_diagnostics,
    load_factor,
    make_factor,
    save_factor,
    stable_pseudoinverse,
    stack_factors,
)
from aftermath_kv.training.losses import (
    load_training_checkpoint,
    reconstruction_loss,
    save_training_checkpoint,
)


@pytest.mark.parametrize(
    "parameterization",
    ("direct_qr", "stiefel", "pseudoinverse", "untied", "naive_tied"),
)
def test_full_rank_factor_is_identity_at_orthogonal_initialization(parameterization):
    torch.manual_seed(7)
    model = make_factor(
        parameterization,
        input_dim=8,
        rank=8,
        initialization="random_orthogonal",
    )
    inputs = torch.randn(2, 5, 8)

    reconstructed = apply_factor(inputs, model.factor(inputs.reshape(-1, 8)))

    torch.testing.assert_close(reconstructed, inputs, atol=2e-5, rtol=2e-5)


def test_qr_factor_is_orthonormal_and_has_finite_gradients():
    torch.manual_seed(11)
    model = make_factor("direct_qr", 12, 5, initialization="random_gaussian")
    samples = torch.randn(4, 9, 12)
    factor = model.factor(samples.reshape(-1, 12))
    gram = factor.encoder.T @ factor.encoder
    torch.testing.assert_close(gram, torch.eye(5), atol=1e-5, rtol=1e-5)

    apply_factor(samples, factor).square().mean().backward()

    assert model.raw.grad is not None
    assert torch.isfinite(model.raw.grad).all()


def test_stable_cholesky_pseudoinverse_matches_torch_pinverse():
    torch.manual_seed(13)
    matrix = torch.randn(16, 6, dtype=torch.float64)
    decoder, gram = stable_pseudoinverse(
        matrix, relative_epsilon=1e-8, minimum_epsilon=1e-10
    )

    expected = torch.linalg.pinv(matrix.float()).to(matrix.dtype)
    torch.testing.assert_close(decoder, expected, atol=2e-5, rtol=2e-5)
    assert torch.linalg.cholesky_ex(gram).info.item() == 0


@pytest.mark.parametrize("regularization", ("ridge", "soft_orthogonality", "logdet_scale"))
def test_pseudoinverse_fp32_backward_is_finite(regularization):
    model = make_factor(
        "pseudoinverse", 16, 8, initialization="random_orthogonal",
        regularization=regularization, regularization_weight=1e-3,
    )
    inputs = torch.randn(2, 4, 16, dtype=torch.float32)
    factor = model.factor(inputs.reshape(-1, 16))
    loss = apply_factor(inputs, factor).square().mean() + model.regularization_loss()

    loss.backward()

    assert model.raw.dtype == torch.float32
    assert model.raw.grad is not None
    assert torch.isfinite(model.raw.grad).all()


def test_structured_factor_checkpoint_and_legacy_reader(tmp_path):
    encoder = torch.randn(8, 3)
    decoder = torch.randn(3, 8)
    path = tmp_path / "factor.pt"
    save_factor(path, FactorPair(encoder, decoder, "untied", {"seed": 2}))

    loaded = load_factor(path)

    assert loaded.parameterization == "untied"
    assert loaded.metadata == {"seed": 2}
    torch.testing.assert_close(loaded.encoder, encoder)
    torch.testing.assert_close(loaded.decoder, decoder)

    legacy_path = tmp_path / "legacy.pt"
    torch.save(encoder, legacy_path)
    legacy = load_factor(legacy_path, rank=2)
    torch.testing.assert_close(legacy.encoder, encoder[:, :2])
    torch.testing.assert_close(legacy.decoder, encoder[:, :2].T)


def test_per_head_factor_stack_and_cache_storage():
    factors = [
        FactorPair(torch.randn(8, 3), torch.randn(3, 8), "untied") for _ in range(2)
    ]
    stacked = stack_factors(factors)
    cache = torch.randn(1, 2, 17, 3)
    reconstructed = torch.einsum("bhsr,hrd->bhsd", cache, stacked.decoder)

    assert stacked.encoder.shape == (2, 8, 3)
    assert reconstructed.shape == (1, 2, 17, 8)
    assert cache.numel() == 1 * 2 * 17 * 3


def test_key_and_value_folding_matches_unfolded_untied_factors():
    torch.manual_seed(17)
    batch, sequence, hidden, kv_heads, query_groups, head_dim, rank = 2, 4, 12, 2, 2, 6, 3
    inputs = torch.randn(batch, sequence, hidden)
    key_weight = torch.randn(kv_heads, head_dim, hidden)
    value_weight = torch.randn(kv_heads, head_dim, hidden)
    key_encoder = torch.randn(head_dim, rank)
    key_decoder = torch.randn(rank, head_dim)
    value_encoder = torch.randn(kv_heads, head_dim, rank)
    value_decoder = torch.randn(kv_heads, rank, head_dim)

    keys = torch.einsum("bsh,ndh->bnsd", inputs, key_weight)
    folded_key_weight = torch.einsum("dr,ndh->nrh", key_encoder, key_weight)
    folded_keys = torch.einsum("bsh,nrh->bnsr", inputs, folded_key_weight)
    torch.testing.assert_close(
        torch.einsum("bnsr,rd->bnsd", folded_keys, key_decoder),
        torch.einsum("bnse,er,rd->bnsd", keys, key_encoder, key_decoder),
    )

    folded_value_weight = torch.einsum("ndr,ndh->nrh", value_encoder, value_weight)
    low_values = torch.einsum("bsh,nrh->bnsr", inputs, folded_value_weight)
    attention = torch.softmax(
        torch.randn(batch, kv_heads * query_groups, sequence, sequence), dim=-1
    )
    repeated_low = low_values.repeat_interleave(query_groups, dim=1)
    low_output = attention @ repeated_low
    output_weight = torch.randn(hidden, kv_heads * query_groups * head_dim)
    folded_blocks = []
    for kv_head in range(kv_heads):
        for _ in range(query_groups):
            index = len(folded_blocks)
            output_block = output_weight[:, index * head_dim : (index + 1) * head_dim]
            folded_blocks.append(output_block @ value_decoder[kv_head].T)
    folded_output_weight = torch.cat(folded_blocks, dim=1)
    folded_output = low_output.transpose(1, 2).reshape(batch, sequence, -1) @ folded_output_weight.T

    decoded = torch.einsum(
        "bgsr,grd->bgsd",
        low_output,
        value_decoder.repeat_interleave(query_groups, dim=0),
    )
    unfolded_output = decoded.transpose(1, 2).reshape(batch, sequence, -1) @ output_weight.T
    torch.testing.assert_close(folded_output, unfolded_output, atol=1e-5, rtol=1e-5)


def test_factor_diagnostics_report_conditioning():
    factor = FactorPair(torch.eye(6)[:, :3], torch.eye(6)[:3], "direct_qr")
    diagnostics = factor_diagnostics(factor)

    assert diagnostics["condition_number"] == pytest.approx(1.0)
    assert diagnostics["orthogonality_error"] == pytest.approx(0.0)


def test_attention_auxiliary_uses_attention_output_error():
    torch.manual_seed(19)
    reference = torch.randn(2, 4, 8)
    prediction = reference + 0.1 * torch.randn_like(reference)
    reference_attention = torch.randn(2, 4, 8)
    prediction_attention = reference_attention + 0.2 * torch.randn_like(reference_attention)

    combined = reconstruction_loss(
        reference,
        prediction,
        "relative_attention_aux",
        reference_attention,
        prediction_attention,
    )
    expected = reconstruction_loss(reference, prediction) + 0.001 * reconstruction_loss(
        reference_attention, prediction_attention
    )

    torch.testing.assert_close(combined, expected)
    with pytest.raises(ValueError, match="requires both attention outputs"):
        reconstruction_loss(reference, prediction, "relative_attention_aux")


def test_training_checkpoint_round_trip(tmp_path):
    model = torch.nn.Linear(5, 3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=4)
    inputs = torch.randn(2, 5)
    loss = model(inputs).square().mean()
    loss.backward()
    optimizer.step()
    scheduler.step()
    best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    path = tmp_path / "checkpoint.pt"
    save_training_checkpoint(
        path,
        models=[model],
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=2,
        global_step=7,
        best_loss=0.125,
        best_states=[best_state],
    )
    restored = torch.nn.Linear(5, 3)
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-4)
    restored_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        restored_optimizer, T_max=4
    )
    resumed = load_training_checkpoint(
        path,
        models=[restored],
        optimizer=restored_optimizer,
        scheduler=restored_scheduler,
    )

    assert resumed is not None
    start_epoch, global_step, best_loss, best_states = resumed
    assert (start_epoch, global_step, best_loss) == (3, 7, 0.125)
    assert best_states is not None
    for expected, actual in zip(model.parameters(), restored.parameters(), strict=True):
        torch.testing.assert_close(actual, expected)
    for key, value in best_state.items():
        torch.testing.assert_close(best_states[0][key], value)
