from collections.abc import Callable

import torch

_EPS = 1e-5

def compute_accuracy_single_step(
    pred_ids: torch.Tensor,  # shape: [1, seq_len]
    target_ids: torch.Tensor,  # shape: [1, seq_len]
    loss_mask: torch.Tensor | None,  # shape: [1, seq_len]
    prev_correct: torch.Tensor | None,  # shape: [1, seq_len]
):
    """Compute full and conditional accuracy counts for a single speculative step.

    Args:
        pred_ids: Predicted token IDs.
        target_ids: Ground-truth token IDs.
        loss_mask: If provided, restricts accuracy to masked positions.
        prev_correct: Boolean mask of positions correct so far. Updated in place
            via logical AND with the current step's correctness.

    Returns:
        Tuple of (full_correct, full_total, cond_correct, cond_total) as raw
        counts suitable for distributed reduction before computing ratios.
    """
    correct = pred_ids == target_ids
    cond_total = torch.tensor(correct.numel(), dtype=torch.float, device=correct.device)
    if prev_correct is not None:
        cond_total = prev_correct.sum().float()
        correct = torch.logical_and(prev_correct, correct, out=prev_correct)
    if loss_mask is not None:
        correct = torch.masked_select(correct, loss_mask.to(torch.bool))

    correct_sum = correct.float().sum()
    full_total = torch.tensor(correct.numel(), dtype=torch.float, device=correct.device)

    return correct_sum, full_total, correct_sum, cond_total


@torch.no_grad()
def compute_accuracy_multi_step(
    pred_ids: torch.Tensor,  # shape: [1, seq_len]
    target_ids: torch.Tensor,  # shape: [1, seq_len]
    loss_mask: torch.Tensor,  # shape: [1, seq_len]
    pos_idx: torch.Tensor,  # shape: [1, seq_len]
    num_pos: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-position correct/total counts across multiple speculative steps.

    Args:
        pred_ids: Predicted token IDs.
        target_ids: Ground-truth token IDs.
        loss_mask: Boolean mask selecting positions to evaluate.
        pos_idx: Position index within each speculative block (e.g. 0,1,2,3,0,1,2,3).
        num_pos: Number of distinct positions (i.e. block size).

    Returns:
        Tuple of (correct_per_pos, total_per_pos) both with shape [num_pos].
        Overall counts can be derived by summing these.
    """
    correct = pred_ids == target_ids
    correct = torch.masked_select(correct, loss_mask.to(torch.bool))
    pos_idx = torch.masked_select(pos_idx, loss_mask.to(torch.bool))

    correct_per_pos = torch.zeros(num_pos, dtype=torch.float, device=correct.device)
    total_per_pos = torch.zeros(num_pos, dtype=torch.float, device=correct.device)
    correct_per_pos.scatter_add_(0, pos_idx, correct.float())
    total_per_pos.scatter_add_(0, pos_idx, torch.ones_like(correct, dtype=torch.float))

    return correct_per_pos, total_per_pos  # shape: [num_pos], [num_pos]


def kl_div_loss(
    logits: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
    targets: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
):
    """Compute per-position KL divergence from draft logits to target logits.

    Args:
        logits: Draft model logits (log-softmax applied internally).
        targets: Target model logits (softmax applied internally).

    Returns:
        Per-position KL divergence with shape [1, seq_len].
    """
    logits = torch.nn.functional.log_softmax(logits, dim=-1)
    target_p = torch.nn.functional.softmax(targets, dim=-1)
    elementwise_loss = torch.nn.functional.kl_div(
        logits, target_p, reduction="none", log_target=False
    ).sum(dim=-1)  # shape: [1, seq_len]

    return elementwise_loss  # noqa: RET504


def ce_loss(
    logits: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
    targets: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
):
    """Compute per-position cross-entropy loss using argmax of target logits as labels.

    Args:
        logits: Draft model logits.
        targets: Target model logits (argmax taken to produce hard labels).

    Returns:
        Per-position cross-entropy loss with shape [1, seq_len].
    """
    batch_size, seq_len, draft_vocab_size = logits.shape
    target_ids = torch.argmax(targets, dim=-1)  # shape: [1, seq_len]

    elementwise_loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, draft_vocab_size),
        target_ids.reshape(-1),
        reduction="none",
        ignore_index=-100,
    ).reshape(batch_size, seq_len)

    return elementwise_loss  # noqa: RET504


def tv_loss(
    logits: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
    targets: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
):
    """Compute per-position total variation (TV) distance from draft to target.

    The rejection-sampling acceptance rate of speculative decoding equals the
    distributional overlap between target and draft,
    ``alpha = sum_v min(p_v, q_v) = 1 - d_TV(p, q)``. Minimizing this TV distance
    therefore directly optimizes the acceptance rate, whereas cross-entropy and
    KL only optimize it indirectly (KL is a loose upper bound on TV via Pinsker).

    Args:
        logits: Draft model logits (softmax applied internally to form q).
        targets: Target model logits (softmax applied internally to form p).

    Returns:
        Per-position TV distance with shape [1, seq_len].
    """
    draft_p = torch.nn.functional.softmax(logits, dim=-1)
    target_p = torch.nn.functional.softmax(targets, dim=-1)
    overlap = torch.minimum(draft_p, target_p).sum(dim=-1)  # shape: [1, seq_len]
    elementwise_loss = 1.0 - overlap

    return elementwise_loss  # noqa: RET504


def neg_log_acceptance_loss(
    logits: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
    targets: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
):
    """Compute per-position negative log-acceptance (LK) loss.

    The speculative-decoding acceptance rate equals the draft/target distribution
    overlap, ``alpha = sum_v min(p_v, q_v)`` (the same quantity computed in
    ``tv_loss``). This loss is ``-log(alpha)``. Its gradient is
    ``(1 / alpha) * grad(TV)``: the ``1 / alpha`` factor amplifies the otherwise
    vanishing TV gradient when overlap is low (early training), giving TV's
    acceptance-optimal target a usable gradient from a cold start. When the target
    is a point mass, this loss reduces to cross-entropy.

    Args:
        logits: Draft model logits (softmax applied internally to form q).
        targets: Target model logits (softmax applied internally to form p).

    Returns:
        Per-position negative log-acceptance with shape [1, seq_len].
    """
    draft_p = torch.nn.functional.softmax(logits, dim=-1)
    target_p = torch.nn.functional.softmax(targets, dim=-1)
    overlap = torch.minimum(draft_p, target_p).sum(dim=-1)  # alpha, shape: [1, seq_len]
    elementwise_loss = -torch.log(overlap.clamp_min(_EPS))

    return elementwise_loss  # noqa: RET504


def dflash_loss_decay(pos_idx: torch.Tensor, gamma: float):
    """Compute DFlash-style exponential decay weights per position.

    Position 0 gets weight 0, position 1 gets weight 1, and subsequent positions
    decay as exp(-(pos - 1) / gamma).

    Args:
        pos_idx: Position indices within each speculative block.
        gamma: Decay rate (higher = slower decay).

    Returns:
        Decay multiplier tensor with same shape as pos_idx.
    """
    # pos_idx = 0 1 2 3 0 1 2 3, block_size = 4
    decay_mult = torch.exp(-((pos_idx - 1).clamp(min=0)) / gamma)
    # decay_mult = e^-(0 0 1 2 0 0 1 2) / gamma
    decay_mult = decay_mult * (pos_idx != 0).to(decay_mult.dtype)
    # w = 0 1 e^-1/gamma e^-2/gamma 0 1 e^-1/gamma e^-2/gamma
    return decay_mult  # noqa: RET504


def exp_loss_decay(pos_idx: torch.Tensor, gamma: float):
    """Compute simple exponential decay weights as gamma^pos_idx.

    Args:
        pos_idx: Position indices within each speculative block.
        gamma: Base of the exponent (typically in (0, 1]).

    Returns:
        Decay multiplier tensor with same shape as pos_idx.
    """
    return gamma**pos_idx


def resolve_loss_fn(
    name: str,
) -> "Callable[[torch.Tensor, torch.Tensor], torch.Tensor]":
    """Resolves a loss function given its abbreviated name.

    Args:
        name: ``"kl_div"`` for KL-divergence, ``"ce"`` for cross-entropy,
            ``"tv"`` for total variation, or ``"nla"`` for negative
            log-acceptance.

    Returns:
        The corresponding loss function.

    Raises:
        ValueError: If *name* is not a recognised loss function.
    """
    loss_fn_map: dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = {
        "kl_div": kl_div_loss,
        "ce": ce_loss,
        "tv": tv_loss,
        "nla": neg_log_acceptance_loss,
    }
    if name not in loss_fn_map:
        raise ValueError(
            f"Unknown loss function '{name}'. Choose from: {sorted(loss_fn_map.keys())}"
        )
    return loss_fn_map[name]


def loss_function(
    logits: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
    targets: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
    loss_mask: torch.Tensor,  # shape: [1, seq_len]
    pos_idx: torch.Tensor,  # shape: [1, seq_len]
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = kl_div_loss,
    decay_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
):
    """Compute masked, optionally position-decayed training loss.

    Args:
        logits: Draft model logits.
        targets: Target model logits.
        loss_mask: Boolean mask selecting positions to include in the loss.
        pos_idx: Position indices within each speculative block.
        loss_fn: Per-position loss function (default: kl_div_loss).
        decay_fn: Optional position-dependent decay weighting function.

    Returns:
        Scalar mean loss across the batch.
    """
    elementwise_loss = loss_fn(logits, targets)  # shape: [1, seq_len]

    loss_mask = loss_mask.to(elementwise_loss.dtype)
    elementwise_loss = elementwise_loss * loss_mask

    if decay_fn is not None:
        decay_mult = decay_fn(pos_idx.to(elementwise_loss.dtype))
        elementwise_loss = elementwise_loss * decay_mult

    denominator = loss_mask.sum(dim=1) + _EPS

    batch_loss = torch.sum(elementwise_loss, dim=1) / denominator  # shape: [1]
    return batch_loss.mean()  # shape: []


def make_depth_weights(
    T: int,
    block_size: int,
    device: torch.device,
    dtype: torch.dtype,
    gamma: float = 4.0,
    mode: str = "decay",
) -> torch.Tensor:
    """Create DFlash depth weights. Position 0 is anchor, so weight is 0."""
    pos_idx = torch.arange(T, device=device) % block_size
    valid = pos_idx != 0

    if mode == "decay":
        weights = torch.exp(-((pos_idx - 1).clamp(min=0)).to(dtype) / gamma)
    elif mode == "flat":
        weights = torch.ones_like(pos_idx, dtype=dtype)
    elif mode == "increase":
        denom = max(block_size - 2, 1)
        weights = 1.0 + ((pos_idx - 1).clamp(min=0)).to(dtype) / denom
    else:
        raise ValueError(f"Unknown depth_weight_mode={mode}")

    weights = weights * valid.to(dtype)
    return weights.view(1, T)

def dtopk_margin_loss_function(
    draft_logits: torch.Tensor,
    target_logits: torch.Tensor,
    loss_mask: torch.Tensor,
    block_size: int,
    gamma: float = 4.0,
    topk_k: int = 128,
    temperature: float = 1.0,
    topk_lambda: float = 1.0,
    margin_lambda: float = 0.02,
    depth_weight_mode: str = "decay",
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Depth-aware Top-K margin distillation loss.

    draft_logits: [B, T, V]
    target_logits: [B, T, V]
    loss_mask: [B, T]
    """

    B, T, V = draft_logits.shape
    K = min(topk_k, V)

    # Hard CE target = verifier argmax.
    hard_targets = torch.argmax(target_logits, dim=-1)

    ce_per_pos = torch.nn.functional.cross_entropy(
        draft_logits.reshape(B * T, V),
        hard_targets.reshape(B * T),
        reduction="none",
        ignore_index=-100,
    ).view(B, T)

    # Teacher Top-K.
    # Keep full logits in bf16/fp16; only cast small top-K tensors to fp32.
    topk_values_t, topk_indices_t = torch.topk(
        target_logits,
        k=K,
        dim=-1,
    )
    topk_values_t = topk_values_t.float()

    # Student logits at teacher Top-K ids.
    topk_values_s = torch.gather(
        draft_logits,
        dim=-1,
        index=topk_indices_t,
    ).float()

    # Top-K distribution matching.
    q_topk = torch.nn.functional.softmax(topk_values_t / temperature, dim=-1)
    log_p_topk = torch.nn.functional.log_softmax(topk_values_s / temperature, dim=-1)

    topk_per_pos = -(q_topk * log_p_topk).sum(dim=-1)
    topk_per_pos = topk_per_pos * (temperature**2)

    # Margin matching.
    if K > 1:
        margin_t = topk_values_t[..., :-1] - topk_values_t[..., 1:]
        margin_s = topk_values_s[..., :-1] - topk_values_s[..., 1:]
        margin_per_pos = ((margin_s - margin_t) ** 2).mean(dim=-1)
    else:
        margin_per_pos = torch.zeros_like(topk_per_pos)

    # DFlash depth weights.
    depth_w = make_depth_weights(
        T=T,
        block_size=block_size,
        device=draft_logits.device,
        dtype=torch.float32,
        gamma=gamma,
        mode=depth_weight_mode,
    )

    mask = loss_mask.to(torch.float32).view(B, T)
    valid_w = mask * depth_w
    denom = valid_w.sum(dim=1).clamp_min(_EPS)

    ce_loss = ((ce_per_pos.float() * valid_w).sum(dim=1) / denom).mean()
    topk_loss = ((topk_per_pos * valid_w).sum(dim=1) / denom).mean()
    margin_loss = ((margin_per_pos * valid_w).sum(dim=1) / denom).mean()

    total_loss = ce_loss + topk_lambda * topk_loss + margin_lambda * margin_loss

    metrics = {
        "dtopk_ce_loss": ce_loss.detach(),
        "dtopk_topk_loss": topk_loss.detach(),
        "dtopk_margin_loss": margin_loss.detach(),
    }

    return total_loss, metrics
