import torch

from torch import Tensor
from typing import Union, Tuple
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.typing import OptPairTensor, OptTensor, Size
from torch_geometric.utils import scatter


class ACM_GIN_Adapter(MessagePassing):
    """ACM-GIN conv returning (mixed_output, alpha_cat, x_aggr).

    Shared references to the backbone's pre-trained nn modules.
    """

    def __init__(
        self,
        nn_lowpass: torch.nn.Module,
        nn_highpass: torch.nn.Module,
        nn_fullpass: torch.nn.Module,
        nn_lowpass_proj: torch.nn.Module,
        nn_highpass_proj: torch.nn.Module,
        nn_fullpass_proj: torch.nn.Module,
        nn_mix: torch.nn.Module,
        T: float = 3.0,
        **kwargs,
    ):
        kwargs.setdefault("aggr", "add")
        super().__init__(**kwargs)
        self.nn_lowpass = nn_lowpass
        self.nn_highpass = nn_highpass
        self.nn_fullpass = nn_fullpass
        self.nn_lowpass_proj = nn_lowpass_proj
        self.nn_highpass_proj = nn_highpass_proj
        self.nn_fullpass_proj = nn_fullpass_proj
        self.nn_mix = nn_mix
        self.sigmoid = torch.nn.Sigmoid()
        self.softmax = torch.nn.Softmax(dim=1)
        self.T = T
        # Intentionally no reset_parameters(). These modules are shared with
        # the frozen, pre-trained backbone.

    def forward(
        self,
        x: Union[Tensor, OptPairTensor],
        edge_index: Tensor,
        edge_weight: OptTensor = None,
        size: Size = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        if isinstance(x, Tensor):
            x: OptPairTensor = (x, x)

        # propagate_type: (x: OptPairTensor, edge_weight: OptTensor)
        out = self.propagate(edge_index, x=x, edge_weight=edge_weight, size=size)

        deg = scatter(edge_weight, edge_index[1], 0, out.size(0), reduce="sum")
        deg_inv = 1.0 / deg
        deg_inv.masked_fill_(deg_inv == float("inf"), 0)
        out = deg_inv.view(-1, 1) * out

        # Raw degree-normalised aggregation A_rw @ x, BEFORE channel decomposition.
        # Analogous to AdapterGNN's x_aggr (raw neighbour sum before the MLP).
        x_aggr = out

        x_r = x[1]
        if x_r is None:
            raise ValueError(
                "ACM_GIN_Adapter requires a non-None target-node feature tensor "
                "(x[1]). Got x_r=None."
            )
        out_lowpass = (x_r + out) / 2.0
        out_highpass = (x_r - out) / 2.0

        # Per-channel MLPs (using backbone's frozen weights)
        out_lowpass = self.nn_lowpass(out_lowpass)
        out_highpass = self.nn_highpass(out_highpass)
        out_fullpass = self.nn_fullpass(x_r)

        # Per-node mixing coefficients
        alpha_lowpass = self.sigmoid(self.nn_lowpass_proj(out_lowpass))
        alpha_highpass = self.sigmoid(self.nn_highpass_proj(out_highpass))
        alpha_fullpass = self.sigmoid(self.nn_fullpass_proj(out_fullpass))
        alpha_cat = torch.concat(
            [alpha_lowpass, alpha_highpass, alpha_fullpass], dim=1
        )
        alpha_cat = self.softmax(self.nn_mix(alpha_cat / self.T))

        # Mixed output (same as original ACM-GIN backbone)
        mixed = alpha_cat[:, 0].view(-1, 1) * out_lowpass
        mixed = mixed + alpha_cat[:, 1].view(-1, 1) * out_highpass
        mixed = mixed + alpha_cat[:, 2].view(-1, 1) * out_fullpass

        return mixed, alpha_cat, x_aggr

    def message(self, x_j: Tensor, edge_weight: Tensor) -> Tensor:
        return edge_weight.view(-1, 1) * x_j
