"""Encode standardized EEG into signed spikes on the original sample grid."""

import torch
from snntorch import spikegen
from torch import Tensor


def encode(inputs: Tensor, method: str, steps: int, threshold: float = 0.5) -> Tensor:
    """Return signed events with shape [steps, batch, channels, samples]."""
    if steps < 1 or inputs.shape[-1] < steps or threshold <= 0:
        raise ValueError("Require 1 <= steps <= samples and a positive threshold")
    if method == "rate":
        polarity = inputs.sign()
        probability = (inputs.abs() / 3).clamp(max=1).contiguous()
        return spikegen.rate(probability, num_steps=steps) * polarity
    if method == "delta":
        # Detect signed sample-to-sample changes, then present contiguous
        # portions of the window in chronological order across simulation steps.
        events = spikegen.delta(inputs.movedim(-1, 0), threshold=threshold, padding=True, off_spike=True)
        events = events.movedim(0, -1)
        samples = torch.arange(inputs.shape[-1], device=inputs.device)
        step_index = (samples * steps) // inputs.shape[-1]
        mask = torch.arange(steps, device=inputs.device)[:, None] == step_index
        return events.unsqueeze(0) * mask[:, None, None, :]
    raise ValueError(f"Unknown spike encoding: {method}")
