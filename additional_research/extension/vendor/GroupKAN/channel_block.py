# Extracted without changes from liguojie09/GroupKAN KANet.py at d3b2cb39.
import torch
from torch import nn
from .kan import KANLinear

class GroupKANChannelBlock(nn.Module):
    def __init__(self, in_channels, group=16, grid_size=5, spline_order=3):
        super(GroupKANChannelBlock, self).__init__()
        assert in_channels % group == 0, "in_channels must be divisible by group"

        self.in_channels = in_channels
        self.group = group
        self.ch_per_group = in_channels // group
        # init group-wise KANLinear modules
        self.group_kan = nn.ModuleList([
            KANLinear(self.ch_per_group, self.ch_per_group, grid_size=grid_size, spline_order=spline_order)
            for _ in range(group)
        ])

    def forward(self, x):
        """
        Args:
            x: tensor of shape [B, N, C]
        Returns:
            x_out: tensor of shape [B, N, C], after group-wise KAN mapping
        """
        B, N, C = x.shape
        group_outputs = []
        for g in range(self.group):
            ch_start = g * self.ch_per_group
            ch_end = (g + 1) * self.ch_per_group
            x_g = x[:, :, ch_start:ch_end]  # [B, N, ch_per_group]
            x_g = x_g.reshape(B * N, self.ch_per_group)  # [B*N, ch_per_group]
            kan_out = self.group_kan[g](x_g)  # [B*N, ch_per_group]
            kan_out = kan_out.view(B, N, ch_end - ch_start)  # [B, N, ch_per_group]
            group_outputs.append(kan_out)
        x_out = torch.cat(group_outputs, dim=2)  # [B, N, C]
        return x_out

