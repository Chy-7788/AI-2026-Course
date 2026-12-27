"""Fixed detached pixel-space affine: continuous RGB512 -> aligned RGB112.

Uses the project's existing grid_sample convention (bilinear, zero padding,
align_corners=False). The supplied matrix is cv2's forward source->destination
pixel-center transform, so sampling needs its inverse. This does not implement
landmark detection or derivatives of the matrix with respect to input pixels.
"""
import hashlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .fixed_graph import require


class FixedAlignment512(nn.Module):
    def __init__(self, matrix):
        super().__init__()
        matrix = np.asarray(matrix, dtype=np.float64)
        require(matrix.shape == (2, 3) and bool(np.isfinite(matrix).all()), "Finite fixed 2x3 affine required")
        homogeneous = np.vstack((matrix, [0., 0., 1.]))
        require(abs(np.linalg.det(homogeneous)) > 1e-12, "Degenerate fixed affine")
        inverse = np.linalg.inv(homogeneous)
        self.register_buffer("forward_matrix", torch.from_numpy(matrix.copy()))
        self.register_buffer("inverse_matrix", torch.from_numpy(inverse.copy()))
        # cv2's integer destination coordinates denote pixel centers. Map them
        # through inverse M, then normalize centers for align_corners=False.
        axis = torch.arange(112, dtype=torch.float64)
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        dest = torch.stack((xx, yy, torch.ones_like(xx)), dim=-1)
        source = dest @ self.inverse_matrix.T
        grid = torch.stack((2 * (source[..., 0] + .5) / 512 - 1,
                            2 * (source[..., 1] + .5) / 512 - 1), dim=-1)[None].float()
        self.register_buffer("grid", grid.detach())
        self.eval().requires_grad_(False)

    def forward(self, pixels):
        require(pixels.device.type == "cpu" and pixels.dtype == torch.float32
                and pixels.shape == (1, 3, 512, 512) and bool(torch.isfinite(pixels).all()),
                "Only finite CPU float32 batch1 RGB512, pixel units0..255")
        require(not self.grid.requires_grad and not self.forward_matrix.requires_grad
                and not self.inverse_matrix.requires_grad, "Affine/grid must stay detached")
        return F.grid_sample(pixels, self.grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    def fingerprint(self):
        digest = hashlib.sha256()
        for name, value in self.named_buffers():
            digest.update(name.encode()); digest.update(value.detach().numpy().tobytes())
        return digest.hexdigest()
