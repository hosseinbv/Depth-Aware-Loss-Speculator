"""Metrics and loss functions for DFlash draft model."""

from collections.abc import Callable
from functools import partial
from typing import Any

import torch

from speculators.models.metrics import (
    compute_accuracy_multi_step,
    dflash_loss_decay,
    dtopk_margin_loss_function,
    kl_div_loss,
    loss_function,
)

DFLASH_LOSS_NAME = "dtopk_margin"
# DFLASH_LOSS_NAME = "kl_div"

def compute_metrics(
    logits: torch.Tensor,  # shape: [1, num_anchors*block_size, draft_vocab_size]
    targets: torch.Tensor,  # shape: [1, num_anchors*block_size, draft_vocab_size]
    loss_mask: torch.Tensor,  # shape: [1, num_anchors*block_size]
    block_size: int = 1,
    gamma: float = 4.0,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = kl_div_loss,
) -> tuple[torch.Tensor, dict]:
    """Compute loss and accuracy metrics for draft model predictions.

    Args:
        logits: Model logits [1, T, V]
        targets: Target logits [1, T, V]
        loss_mask: Binary mask [1, T]
        block_size: Block size for per-position metrics
        gamma: Temperature for exponential decay in loss weighting
        loss_fn: Loss function

    Returns:
        Tuple of (loss, metrics_dict) where metrics_dict contains:
            - loss: Scalar loss value
            - full_acc: Overall accuracy
            - position {i} acc: Accuracy at position i within blocks
    """
    if loss_fn is None:
        loss_fn = kl_div_loss
    seq_len = logits.shape[1]
    pos_idx = torch.arange(seq_len, device=logits.device) % block_size
    pos_idx = pos_idx.unsqueeze(0)  # shape: [1, T]

    extra_metrics: dict[str, Any] = {}

    if DFLASH_LOSS_NAME == "dtopk_margin":
        loss, extra_metrics = dtopk_margin_loss_function(
            draft_logits=logits,
            target_logits=targets,
            loss_mask=loss_mask,
            block_size=block_size,
            gamma=gamma,
            topk_k=128,
            temperature=1.0,
            topk_lambda=1.0,
            margin_lambda=0.02,
            depth_weight_mode="decay",
        )

    elif DFLASH_LOSS_NAME == "kl_div":
        loss = loss_function(
            logits,
            targets,
            loss_mask,
            pos_idx,
            loss_fn=loss_fn,
            decay_fn=partial(dflash_loss_decay, gamma=gamma),
        )

    else:
        raise ValueError(f"Unknown DFLASH_LOSS_NAME={DFLASH_LOSS_NAME}")
    pred_ids = torch.argmax(logits, dim=-1)
    target_ids = torch.argmax(targets, dim=-1)

    correct_per_pos, total_per_pos = compute_accuracy_multi_step(
        pred_ids, target_ids, loss_mask, pos_idx, block_size
    )

    metrics: dict[str, Any] = {}
    metrics["loss_sum"] = loss.detach().clone()
    metrics["loss_total"] = torch.tensor(1.0, device=logits.device)
    metrics["loss_name_dtopk_margin_sum"] = torch.tensor(
        1.0 if DFLASH_LOSS_NAME == "dtopk_margin" else 0.0,
        device=logits.device,
    )
    metrics["loss_name_dtopk_margin_total"] = torch.tensor(1.0, device=logits.device)

    for k, v in extra_metrics.items():
        metrics[f"{k}_sum"] = v.detach().clone()
        metrics[f"{k}_total"] = torch.tensor(1.0, device=logits.device)

    # Position 0 is the anchor — intentionally excluded from accuracy
    metrics["full_acc_sum"] = correct_per_pos[1:].sum()
    metrics["full_acc_total"] = total_per_pos[1:].sum()

    for pos in range(1, block_size):
        metrics[f"position_{pos}_acc_sum"] = correct_per_pos[pos]
        metrics[f"position_{pos}_acc_total"] = total_per_pos[pos]
    return loss, metrics
