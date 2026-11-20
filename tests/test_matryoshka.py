import torch

from aftermath_kv.decomposition.matryoshka import (
    CayleyBasis,
    centered_pca,
    distillation_loss,
    logical_cache_ratio,
    rank_schedule,
    sample_nested_ranks,
)


def test_centered_pca_and_cayley_are_orthogonal() -> None:
    samples = torch.randn(64, 8, generator=torch.Generator().manual_seed(1))
    mean, initial = centered_pca(samples)
    model = CayleyBasis(initial)
    with torch.no_grad():
        model.raw.normal_()
    basis = model()
    assert mean.shape == (8,)
    assert torch.allclose(basis.T @ basis, torch.eye(8), atol=2e-5, rtol=2e-5)


def test_nested_rank_sampling_is_reproducible() -> None:
    schedule = rank_schedule(128)
    first = sample_nested_ranks((4, 3), schedule, torch.Generator().manual_seed(9))
    second = sample_nested_ranks((4, 3), schedule, torch.Generator().manual_seed(9))
    assert schedule == (16, 32, 48, 64, 80, 96, 112, 128)
    assert torch.equal(first, second)
    assert set(first.flatten().tolist()).issubset(schedule)


def test_distillation_loss_is_finite_and_differentiable() -> None:
    teacher = torch.randn(2, 4, 11)
    student = torch.randn(2, 4, 11, requires_grad=True)
    labels = torch.randint(0, 11, (2, 4))
    loss = distillation_loss(teacher, student, labels)
    loss.backward()
    assert torch.isfinite(loss)
    assert student.grad is not None and torch.isfinite(student.grad).all()


def test_logical_cache_ratio() -> None:
    keys = torch.tensor([[128, 64], [32, 128]])
    values = torch.tensor([[64, 64], [32, 64]])
    assert logical_cache_ratio(keys, values, 128) == 0.5625
