"""Fixed, deterministic frame selection; no trained MCR component."""
import torch
from torch import nn
from .constants import OLD_K
from .sampler import SamplerOutput

class UniformSliceSampler(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("uniform_version", torch.tensor(1))

    @torch.no_grad()
    def forward(self, pixel_values, grid_sizes, merge_sizes, modality_ids):
        packed, grids, lengths, budgets, indices = [], [], [], [], []
        offset = 0
        for i, grid in enumerate(grid_sizes):
            t,h,w = map(int,grid.tolist())
            k = t
            idx = torch.linspace(0,t-1,k,device=pixel_values.device).round().long()
            frames = pixel_values[offset:offset+t*h*w].reshape(t,h*w,-1)
            offset += t*h*w
            packed.append(frames.index_select(0,idx).flatten(0,1))
            g=grid.clone();g[0]=k;grids.append(g)
            lengths.append(k*(h//int(merge_sizes[i]))*(w//int(merge_sizes[i])))
            budgets.append(k);indices.append(idx)
        assert offset == pixel_values.shape[0]
        return SamplerOutput(torch.cat(packed),torch.stack(grids),
            grid_sizes.new_tensor(lengths),grid_sizes.new_tensor(budgets),indices)
