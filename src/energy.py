"""Estimate synaptic arithmetic using actual layer fan-out and input events."""

import torch
from torch import Tensor, nn


class SynapticOperations:
    """Count effective ACs or dense MACs at convolutional and linear layers."""

    def __init__(self, model: nn.Module, spiking: bool) -> None:
        self.totals = {}
        self.events = {}
        self.sites = {}
        self.hooks = []
        self.fanouts = {}
        for name, layer in model.named_modules():
            if isinstance(layer, (nn.Conv1d, nn.Linear)):
                self.hooks.append(layer.register_forward_hook(self.counter(name, spiking)))

    def counter(self, name: str, spiking: bool):
        """Create the operation counter for one layer."""
        def count(layer: nn.Module, args: tuple[Tensor], output: Tensor) -> None:
            inputs = args[0]
            if not spiking:
                width = layer.in_features if isinstance(layer, nn.Linear) else layer.in_channels * layer.kernel_size[0]
                self.totals[name] = self.totals.get(name, 0) + output.numel() * width
                return
            events = torch.count_nonzero(inputs)
            self.events[name] = self.events.get(name, 0) + events
            self.sites[name] = self.sites.get(name, 0) + inputs.numel()
            if isinstance(layer, nn.Linear):
                operations = events * layer.out_features
            else:
                if name not in self.fanouts:
                    positions = torch.arange(output.shape[-1], device=inputs.device) * layer.stride[0]
                    offsets = torch.arange(layer.kernel_size[0], device=inputs.device)
                    indices = positions[:, None] + offsets - layer.padding[0]
                    valid = indices[(indices >= 0) & (indices < inputs.shape[-1])]
                    self.fanouts[name] = torch.bincount(valid.cpu(), minlength=inputs.shape[-1]).to(inputs.device) * layer.out_channels
                operations = ((inputs != 0) * self.fanouts[name]).sum()
            self.totals[name] = self.totals.get(name, 0) + operations
        return count

    def close(self) -> None:
        """Detach the measurement hooks."""
        for hook in self.hooks:
            hook.remove()
