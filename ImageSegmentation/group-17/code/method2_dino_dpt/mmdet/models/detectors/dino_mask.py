# Copyright (c) OpenMMLab. All rights reserved.
"""DINO detector with a DPT dense decoder for instance mask prediction."""
from typing import List, Tuple

import torch
from mmengine import ConfigDict
from torch import Tensor

from mmdet.models.detectors.dino import DINO
from mmdet.models.layers.msda_bf16 import (
    apply_focal_bf16_patch, apply_msda_bf16_patch,
    set_msda_compute_dtype)
from mmdet.registry import MODELS
from mmdet.structures import SampleList
from mmdet.structures.bbox import bbox2roi
from mmdet.structures.mask import mask_target

__all__ = ['DINOMask']

apply_msda_bf16_patch()
apply_focal_bf16_patch()


@MODELS.register_module()
class DINOMask(DINO):
    """DINO + DPT.

    The detection branch is the vanilla DINO (backbone -> neck -> encoder ->
    decoder -> ``DINOHead``).  An extra DPT decoder consumes the intermediate
    ViT features and produces a dense feature map at ``out_stride``; masks are
    obtained by RoIAlign on that map followed by a ``FCNMaskHead``.

    Args:
        dpt (dict): Config of the DPT decoder.
        mask_roi_extractor (dict): Config of the RoI extractor operating on
            the dense DPT feature.
        mask_head (dict): Config of the mask head (``FCNMaskHead``).
        mask_loss_weight (float): Weight of the mask loss. Default: 1.0.
        gt_jitter (float): Relative jitter applied to GT boxes when building
            mask targets. Default: 0.1.
    """

    def __init__(self,
                 dpt: dict = None,
                 mask_roi_extractor: dict = None,
                 mask_head: dict = None,
                 mask_loss_weight: float = 1.0,
                 gt_jitter: float = 0.1,
                 mask_size: int = 28,
                 transformer_amp: bool = False,
                 msda_fp16: bool = False,
                 **kwargs) -> None:
        super().__init__(**kwargs)
        assert dpt is not None and mask_head is not None
        self.dpt = MODELS.build(dpt)
        self.mask_roi_extractor = MODELS.build(mask_roi_extractor)
        self.mask_head = MODELS.build(mask_head)
        self.mask_loss_weight = mask_loss_weight
        self.gt_jitter = gt_jitter
        self.mask_size = mask_size
        # run the DETR transformer in bf16 (mmcv's msda / focal loss are
        # patched to cast internally).  Default False keeps the historical
        # float32 behaviour for the older configs.
        self.transformer_amp = transformer_amp
        if msda_fp16:
            set_msda_compute_dtype(torch.float16)
        self._dpt_feats = None

        self.dpt.init_weights()
        self.mask_head.init_weights()

    # ------------------------------------------------------------------ utils
    def extract_feat(self, batch_inputs: Tensor) -> Tuple[Tensor, ...]:
        """Run the ViT backbone and the detection FPN.

        The four intermediate ViT features are cached for the DPT branch.
        """
        feats = self.backbone(batch_inputs)
        self._dpt_feats = feats
        return self.neck(feats)

    def _transformer_forward(self, img_feats, batch_data_samples):
        """Run the DETR transformer, bf16 or fp32 depending on the flag."""
        if self.transformer_amp:
            head_inputs = self.forward_transformer(img_feats,
                                                   batch_data_samples)
            return _to_float(head_inputs)
        with torch.autocast(device_type='cuda', enabled=False):
            feats = tuple(f.float() for f in img_feats)
            return self.forward_transformer(feats, batch_data_samples)

    def _dense_feat(self) -> Tensor:
        assert self._dpt_feats is not None, \
            'call extract_feat() before the mask branch'
        # mmcv's roi_align has no bfloat16 kernel -> keep the dense feature in
        # float32 before it enters the RoI extractor.
        return self.dpt(self._dpt_feats).float()

    def _jitter_boxes(self, boxes: Tensor, img_shape) -> Tensor:
        if self.gt_jitter <= 0 or boxes.numel() == 0:
            return boxes
        wh = boxes[:, 2:] - boxes[:, :2]
        noise = (torch.rand_like(wh) * 2 - 1) * self.gt_jitter * wh
        boxes = boxes + torch.cat([noise, noise], dim=1)
        h, w = img_shape[:2]
        boxes[:, 0::2].clamp_(min=0, max=w - 1)
        boxes[:, 1::2].clamp_(min=0, max=h - 1)
        return boxes

    # ----------------------------------------------------------------- losses
    def mask_loss(self, batch_data_samples: SampleList) -> dict:
        dense = self._dense_feat()

        proposals, assigned_inds, gt_masks, gt_labels = [], [], [], []
        for data_sample in batch_data_samples:
            gt = data_sample.gt_instances
            boxes = self._jitter_boxes(
                gt.bboxes, data_sample.metainfo['img_shape'])
            proposals.append(boxes)
            assigned_inds.append(
                torch.arange(boxes.shape[0], device=boxes.device))
            gt_masks.append(gt.masks)
            gt_labels.append(gt.labels)

        rois = bbox2roi(proposals)
        if rois.shape[0] == 0:
            return dict(loss_mask=dense.sum() * 0.0)

        roi_feats = self.mask_roi_extractor((dense, ), rois)
        mask_preds = self.mask_head(roi_feats)
        targets = mask_target(
            proposals, assigned_inds, gt_masks,
            ConfigDict(mask_size=self.mask_size))
        labels = torch.cat(gt_labels)
        loss_mask = self.mask_head.loss_mask(mask_preds, targets, labels)
        return dict(loss_mask=loss_mask * self.mask_loss_weight)

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> dict:
        img_feats = self.extract_feat(batch_inputs)
        head_inputs_dict = self._transformer_forward(img_feats,
                                                     batch_data_samples)
        # Hungarian matching / loss bookkeeping stays in float32 for stability
        with torch.autocast(device_type='cuda', enabled=False):
            losses = self.bbox_head.loss(
                **head_inputs_dict, batch_data_samples=batch_data_samples)
        losses.update(self.mask_loss(batch_data_samples))
        return losses

    # -------------------------------------------------------------- inference
    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        img_feats = self.extract_feat(batch_inputs)
        head_inputs_dict = self._transformer_forward(img_feats,
                                                     batch_data_samples)
        # boxes are kept in the network input space, masks are rescaled with
        # the boxes by ``FCNMaskHead.predict_by_feat``.
        results_list = self.bbox_head.predict(
            **head_inputs_dict,
            rescale=False,
            batch_data_samples=batch_data_samples)

        rois = bbox2roi([res.bboxes for res in results_list])
        if rois.shape[0] > 0:
            dense = self._dense_feat()
            roi_feats = self.mask_roi_extractor((dense, ), rois)
            mask_preds = self.mask_head(roi_feats)
            sizes = [res.bboxes.shape[0] for res in results_list]
            mask_preds = mask_preds.split(sizes, dim=0)
            batch_img_metas = [ds.metainfo for ds in batch_data_samples]
            results_list = self.mask_head.predict_by_feat(
                mask_preds,
                results_list,
                batch_img_metas,
                rcnn_test_cfg=self.test_cfg,
                rescale=rescale)

        return self.add_pred_to_datasample(batch_data_samples, results_list)


def _to_float(obj):
    """Recursively cast tensors in a nested container to float32."""
    if torch.is_tensor(obj):
        return obj.float()
    if isinstance(obj, dict):
        return {k: _to_float(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_float(v) for v in obj)
    return obj
