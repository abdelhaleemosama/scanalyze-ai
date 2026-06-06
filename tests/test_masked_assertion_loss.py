import torch

from training.losses import MaskedAssertionBCE


def test_unmentioned_logits_do_not_change_masked_assertion_loss():
    loss_fn = MaskedAssertionBCE()
    targets = torch.tensor([[1.0, 0.0]])
    mask = torch.tensor([[1.0, 0.0]])

    first = loss_fn(torch.tensor([[0.0, -100.0]]), targets, mask)
    second = loss_fn(torch.tensor([[0.0, 100.0]]), targets, mask)

    assert torch.equal(first, second)


def test_all_unmentioned_batch_returns_differentiable_zero():
    logits = torch.tensor([[1.0, -1.0]], requires_grad=True)
    loss = MaskedAssertionBCE()(logits, torch.zeros_like(logits), torch.zeros_like(logits))

    assert loss.item() == 0.0
    assert loss.requires_grad
