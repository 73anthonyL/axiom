"""Training loop for the mixture-of-experts classifier."""

from data import batches_per_epoch, iterate_minibatches
from losses import moe_objective
from optim import AdamW, WarmupCosine, clip_grad_norm


def train_model(model, X, y, config, rng):
    """Fit the model in place for a fixed number of epochs.

    Returns the mean training objective of every epoch.
    """
    model.train()
    params = model.parameters()
    optimiser = AdamW(
        params, config.beta1, config.beta2, config.adam_eps, config.weight_decay
    )
    total_steps = config.epochs * batches_per_epoch(len(X), config.batch_size)
    schedule = WarmupCosine(config.peak_lr, total_steps, config.warmup_fraction)

    history = []
    for _ in range(config.epochs):
        running, seen = 0.0, 0
        for xb, yb in iterate_minibatches(X, y, config.batch_size, rng):
            model.zero_grad()
            gate, expert_probs = model.forward(xb)
            loss, grad_scores, grad_logits = moe_objective(
                gate, expert_probs, yb, config.balance_weight
            )
            model.backward(grad_scores, grad_logits)
            clip_grad_norm(params, config.max_grad_norm)
            optimiser.step(schedule.current())
            schedule.advance()
            running += loss * len(yb)
            seen += len(yb)
        history.append(running / seen)
    return history
