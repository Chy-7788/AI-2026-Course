"""Instance-local deterministic attribute crops; G and E networks stay on GPU.

Only the two bilinear grid_sample operations on the E gradient path execute on
CPU. Grid construction stays on the input device; transfer autograd remains
intact. This is a NEW numerical policy, not a pixel-identical legacy replay.
No global torch.nn.functional function or old source file is modified.
"""
import hashlib
import math
from pathlib import Path
import types

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
EXPECTED_SOURCES = {
    'course/models/frozen_expression_torch_v1.py': 'fb991fa9bfa545ab0d41db0e5aba8ec46606cccebdd15f486dc1b3018ed6d2d5',
    'course/ab_condition_v1/losses.py': '1bd06de2c4a8a8ac7295aa79281de6ce1810cbd3a4ba530172dc1787ee3c20ba',
    'course/identity_geometry_probe_v1/guidance.py': '291c1b9ef715834d79c175babc4943968477ff31109052a7fe1ba12379a9e37a',
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cpu_grid_sample(input_tensor, grid, *, padding_mode):
    """Exact stated bilinear args; .to calls deliberately preserve autograd."""
    if input_tensor.dtype != torch.float32 or grid.dtype != torch.float32:
        raise ValueError('The declared policy requires float32 crop input and grid')
    if grid.device != input_tensor.device:
        raise ValueError('Crop grid must be constructed on the original input device')
    original_device = input_tensor.device
    cpu_input = input_tensor.to(device='cpu', dtype=torch.float32)
    cpu_grid = grid.to(device='cpu', dtype=torch.float32)
    result = F.grid_sample(cpu_input, cpu_grid, mode='bilinear',
                           padding_mode=padding_mode, align_corners=False)
    return result.to(device=original_device, dtype=input_tensor.dtype)


def fixed_crop256_cpu(rgb, box):
    from course.ab_condition_v1.losses import check_rgb, checked_box
    check_rgb(rgb)
    x0, y0, x1, y1 = checked_box(box)
    axis = (torch.arange(256, device=rgb.device, dtype=rgb.dtype) + 0.5) / 256
    yy, xx = torch.meshgrid(axis, axis, indexing='ij')
    grid = torch.stack((2 * (x0 + xx * (x1 - x0)) - 1,
                        2 * (y0 + yy * (y1 - y0)) - 1), dim=-1)[None]
    return cpu_grid_sample(rgb, grid, padding_mode='border')


def mp_forward_cpu_crop(self, rgb, detector_rect):
    if rgb.shape != (1, 3, 256, 256) or rgb.dtype != torch.float32:
        raise ValueError('Original MP float32 batch1 RGB256 required')
    xc, yc, w, h, rotation = [detector_rect[k] for k in
                              ['x_center', 'y_center', 'width', 'height', 'rotation']]
    w *= 1.5
    h *= 1.5
    c = math.cos(rotation)
    s = math.sin(rotation)
    axis = (torch.arange(256, device=rgb.device, dtype=rgb.dtype) + self.sampling_offset) / 256 - .5
    yy, xx = torch.meshgrid(axis, axis, indexing='ij')
    sample_x = xc + c * xx * w - s * yy * h
    sample_y = yc + s * xx * w + c * yy * h
    grid = torch.stack([2 * sample_x - 1, 2 * sample_y - 1], dim=-1).unsqueeze(0)
    crop = cpu_grid_sample(rgb, grid, padding_mode=self.padding)
    # Original MP networks, landmarks, blendshapes and geometry remain unchanged.
    raw = self.landmarks(crop.permute(0, 2, 3, 1))
    local = raw[0].reshape(1, 478, 3) / 256
    x = local[..., 0] - .5
    y = local[..., 1] - .5
    px = xc + c * x * w - s * y * h
    py = yc + s * x * w + c * y * h
    xy = torch.stack([px, py], dim=-1)
    blend = self.blendshapes(xy[:, self.subset] * 256)[0].reshape(1, 52)
    aperture = ((xy[:, 13] - xy[:, 14]).norm(dim=-1) /
                (xy[:, 78] - xy[:, 308]).norm(dim=-1).clamp_min(1e-6))
    return dict(blendshapes=blend, landmarks_xy=xy, mouth_aperture=aperture,
                crop=crop, presence_logit=raw[1], tongue_score=raw[2])


def attributes_with_cpu_crops(self, rgb, box, roi):
    from course.ab_condition_v1.losses import checked_roi
    from course.models.nonidentity_deca import axis_angle_to_matrix
    measured = self.attributes(fixed_crop256_cpu(rgb, box), checked_roi(roi))
    return dict(expression=measured['expression'], rotation=axis_angle_to_matrix(measured['head']),
                geometry=measured['geometry'], geometry_valid=measured['geometry_valid'],
                presence_logit=measured['presence_logit'])


def install(runtime):
    """Call after clean runtime construction, before any prepare/target caching.

    Returns JSON metadata. Original methods live only on the runtime's private
    handle and can be restored with restore(runtime) after all work is done.
    """
    if hasattr(runtime, '_naturalness_cpu_crop_handle'):
        raise ValueError('CPU crop policy already installed on this runtime')
    actual_sources = {name: sha(ROOT / name) for name in EXPECTED_SOURCES}
    if actual_sources != EXPECTED_SOURCES:
        raise ValueError('Original attribute source hashes differ from the reviewed policy')
    if runtime.losses.attributes is not runtime.attributes:
        raise ValueError('Expected shared runtime E instance')
    mp = runtime.attributes.mp
    if type(mp).__name__ != 'FrozenExpressionTorchV1':
        raise ValueError('Unexpected MP wrapper; no patch applied')
    if getattr(runtime.losses._attributes, '__func__', None).__module__ != 'course.identity_geometry_probe_v1.guidance':
        raise ValueError('Unexpected attribute path; no patch applied')
    runtime._naturalness_cpu_crop_handle = dict(mp=mp, old_mp_forward=mp.forward,
                                                losses=runtime.losses, old_attributes=runtime.losses._attributes)
    mp.forward = types.MethodType(mp_forward_cpu_crop, mp)
    runtime.losses._attributes = types.MethodType(attributes_with_cpu_crops, runtime.losses)
    return dict(schema='local_CPU_attribute_grid_policy_v1', module='course.naturalness_deterministic_policy_v1.policy',
                implementation_sha256=sha(__file__), original_source_hashes=actual_sources,
                fixed_source_crop='CPU bilinear grid_sample, border padding, align_corners=False',
                MP_ROI_crop='CPU bilinear grid_sample, original padding, align_corners=False',
                grid_construction='original input device and float32; CPU transfer retains autograd',
                G_network_device='unchanged', E_network_devices='unchanged',
                no_global_function_patch=True, old_sources_modified=False,
                CPU_vs_CUDA_rounding_is_new_policy=True,
                matched_G0_G1_must_use_same_policy=True)


def restore(runtime):
    handle = getattr(runtime, '_naturalness_cpu_crop_handle', None)
    if handle is None:
        return False
    if getattr(handle['mp'].forward, '__func__', None) is not mp_forward_cpu_crop:
        raise ValueError('MP method changed after installation; refuse blind restoration')
    if getattr(handle['losses']._attributes, '__func__', None) is not attributes_with_cpu_crops:
        raise ValueError('Attribute method changed after installation; refuse blind restoration')
    handle['mp'].forward = handle['old_mp_forward']
    handle['losses']._attributes = handle['old_attributes']
    del runtime._naturalness_cpu_crop_handle
    return True
