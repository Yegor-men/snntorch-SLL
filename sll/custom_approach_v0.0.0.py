import torch

torch.manual_seed(0)
torch.cuda.manual_seed_all(0)
torch.set_grad_enabled(False)


class ALIFLayer:
    def __init__(
        self,
        num_in: int,
        num_out: int,
        alpha: float = 0.5,
        beta: float = 0.9,
        threshold: float = 1,
        lr: float = 1e-3,
        device: str = "cuda",
    ) -> None:
        self.num_in = num_in
        self.num_out = num_out
        self.lr = lr
        
        self.w = torch.arctan(torch.randn(num_in, num_out).to(device))

        self.e_syn = torch.zeros_like(self.w)
        self.e_mem = torch.zeros_like(self.w)

        self.syn = torch.zeros(num_out).to(self.w)
        self.alpha = torch.ones_like(self.syn) * alpha
        self.mem = torch.zeros(num_out).to(self.w)
        self.beta = torch.ones_like(self.mem) * beta

        self.t = torch.ones_like(self.mem) * threshold

    def reset_states(
        self,
    ) -> None:
        self.syn.zero_()
        self.mem.zero_()

        self.syn_e.zero_()
        self.mem_e.zero_()

    def update_parameters(
        self,
        reward: float = 0,
    ) -> None:
        delta = reward * self.lr * self.e_mem * torch.tan(self.w)
        if reward < 0:
            delta += torch.randn_like(self.w) * 1e-5
        self.w = torch.arctan(self.w + delta)

    def forward(
        self,
        in_spikes: torch.Tensor,
    ) -> torch.Tensor:
        assert in_spikes.size() == (
            self.num_in,
        ), f"Expected size [{self.num_in}], got {[_ for _ in in_spikes.size()]} instead"
        in_spikes = in_spikes.to(self.w)

        new_trace = torch.broadcast_to(
            in_spikes.unsqueeze(1), (self.num_in, self.num_out)
        )
        alpha_broadcast = torch.broadcast_to(
            self.alpha.unsqueeze(0), (self.num_in, self.num_out)
        )
        beta_broadcast = torch.broadcast_to(
            self.beta.unsqueeze(0), (self.num_in, self.num_out)
        )
        self.e_syn *= alpha_broadcast
        self.e_syn += new_trace
        self.e_mem *= beta_broadcast
        self.e_mem += self.e_syn

        current = in_spikes @ self.w
        self.syn *= self.alpha
        self.syn += current
        self.mem *= self.beta
        self.mem += self.syn

        out_spikes = (self.mem >= self.t).float()

        self.mem -= out_spikes * self.t

        return out_spikes


layer = ALIFLayer(
    num_in=5,
    num_out=5,
)


for i in range(10000):
    foo = torch.rand(5)
    out_spikes = layer.forward(foo)
    layer.update_parameters(reward=1)

print(layer.w)