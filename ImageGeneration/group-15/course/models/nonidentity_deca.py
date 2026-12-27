"""Frozen official DECA E_flame; expose expression and pose only."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]


class DECAExpressionPose(nn.Module):
    feature_dim = 56
    expression_dim = 50
    output_definition = "50 expression coefficients, global axis-angle (3), jaw axis-angle (3); shape/texture/camera/light excluded"

    def __init__(self, checkpoint=None):
        super().__init__()
        checkpoint = Path(checkpoint or ROOT / "weights/deca/deca_model.tar")
        source = json.loads(checkpoint.with_name(checkpoint.name + ".source.json").read_text())
        digest = hashlib.sha256()
        with checkpoint.open("rb") as stream:
            while data := stream.read(8 * 1024 * 1024):
                digest.update(data)
        if digest.hexdigest() != source["sha256"]:
            raise RuntimeError("DECA checkpoint checksum mismatch")
        sys.path.insert(0, str(ROOT / "third_party/DECA"))
        from decalib.models.encoders import ResnetEncoder
        # Official config order: shape100, tex50, exp50, pose6, cam3, light27.
        self.encoder = ResnetEncoder(outsize=236)
        self.checkpoint_serialization = "pytorch_zip" if zipfile.is_zipfile(checkpoint) else "legacy_pytorch_pickle"
        self.unsafe_globals = torch.serialization.get_unsafe_globals_in_checkpoint(checkpoint) if zipfile.is_zipfile(checkpoint) else None
        if self.unsafe_globals:
            raise RuntimeError(f"Review DECA checkpoint globals before loading: {self.unsafe_globals}")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.encoder.load_state_dict(state["E_flame"], strict=True)
        self.checkpoint_sha256 = source["sha256"]
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        # E must stay in evaluation mode even when an owning loss module trains.
        super().train(False)
        return self

    def forward(self, rgb_0_1):
        if rgb_0_1.ndim != 4 or rgb_0_1.shape[1] != 3:
            raise ValueError("E expects a batch of RGB face crops")
        image = F.interpolate(rgb_0_1.float(), size=(224, 224), mode="bilinear", align_corners=False)
        code = self.encoder(image)
        return code[:, 150:206]


def axis_angle_to_matrix(vector):
    """Stable Rodrigues formula, including zero rotations and input gradients."""
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(*vector.shape[:-1], 3, 3)
    theta = torch.linalg.vector_norm(vector, dim=-1)
    first = torch.sinc(theta / torch.pi)[..., None, None]
    second = (.5 * torch.sinc(theta / (2 * torch.pi)).square())[..., None, None]
    eye = torch.eye(3, dtype=vector.dtype, device=vector.device).expand_as(skew)
    return eye + first * skew + second * (skew @ skew)


def rotation_distance(predicted, target):
    relative = axis_angle_to_matrix(predicted) @ axis_angle_to_matrix(target).transpose(-1, -2)
    cosine = ((relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
    antisymmetric = torch.stack([relative[..., 2, 1]-relative[..., 1, 2], relative[..., 0, 2]-relative[..., 2, 0], relative[..., 1, 0]-relative[..., 0, 1]], -1) / 2
    sine = torch.linalg.vector_norm(antisymmetric, dim=-1)
    return torch.atan2(sine, cosine)
