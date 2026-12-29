# Copyright (c) OpenMMLab. All rights reserved.
"""Enable TF32 matmuls (free speedup on Ampere+ GPUs)."""
import torch
from mmengine.hooks import Hook
from mmengine.registry import HOOKS


@HOOKS.register_module()
class TF32Hook(Hook):
    """Turn on TF32 for fp32 matmuls / cudnn convolutions.

    Our DINO transformer is forced to float32 (mmcv's deformable attention has
    no bf16 kernel), so those matmuls would otherwise run without tensor
    cores.  TF32 keeps float32 storage but uses the tensor cores with a
    10-bit mantissa, which is plenty for training.

    Measured on the v5 model (1536, batch 2): 1585 -> 1155 ms/iter (-27%).
    """

    priority = 'VERY_HIGH'

    def before_run(self, runner) -> None:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        runner.logger.info('TF32 enabled (matmul + cudnn)')
