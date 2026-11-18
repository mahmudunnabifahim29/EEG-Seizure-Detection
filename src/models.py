"""Matched convolutional building blocks for Bonn EEG classification."""

from torch import Tensor, nn


class BonnCNN(nn.Module):
    """Two 1D convolutions and one linear classification layer."""

    def __init__(self, input_channels: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(input_channels, 8, 7, stride=2, padding=3)
        self.conv2 = nn.Conv1d(8, 16, 5, stride=2, padding=2)
        self.pool = nn.MaxPool1d(4)
        self.head = nn.Linear(16 * 11, 2)

    def forward(self, inputs: Tensor) -> Tensor:
        """Return two logits per 174-sample window."""
        activity = self.conv2(self.conv1(inputs).relu()).relu()
        return self.head(self.pool(activity).flatten(1))


class BonnSNN(BonnCNN):
    """Use the CNN's layer dimensions with LIF activations and spike counts."""

    def __init__(self) -> None:
        super().__init__()
        import snntorch as snn
        from snntorch import surrogate

        gradient = surrogate.fast_sigmoid()
        self.lif1 = snn.Leaky(beta=0.9, spike_grad=gradient)
        self.lif2 = snn.Leaky(beta=0.9, spike_grad=gradient)
        self.output_lif = snn.Leaky(beta=0.9, spike_grad=gradient)

    def forward(self, inputs: Tensor) -> Tensor:
        """Reset membrane states and sum the output spikes across steps."""
        self.lif1.reset_mem()
        self.lif2.reset_mem()
        self.output_lif.reset_mem()
        counts = inputs.new_zeros(inputs.shape[1], 2)
        for events in inputs.unbind():
            spikes, _ = self.lif1(self.conv1(events))
            spikes, _ = self.lif2(self.conv2(spikes))
            spikes, _ = self.output_lif(self.head(self.pool(spikes).flatten(1)))
            counts = counts + spikes
        return counts
