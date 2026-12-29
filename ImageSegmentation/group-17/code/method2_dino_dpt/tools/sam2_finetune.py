# -*- coding: utf-8 -*-
"""Fine-tune SAM2's prompt encoder + mask decoder on our instance-seg dataset.

Frozen:  image encoder (Hiera)
Trained: sam_prompt_encoder + sam_mask_decoder
Prompt:  GT box (xyxy, pixels of the 1024 input frame)
Target:  GT instance mask
Loss:    sigmoid focal + dice on the 256x256 low-res logits

The wheel does not ship `sam2.training`, so this script re-implements the
training loop, closely following `SAM2ImagePredictor.set_image/_predict`.

Usage:
    python tools/sam2_finetune.py \
        --data-root /data/work/img_seg_datasets \
        --ann annotations/train.json --img-prefix rgb/train \
        --val-ann annotations/val.json --val-prefix rgb/val \
        --sam-ckpt ckpts/sam2.1_hiera_base_plus.pt \
        --out /data/work/runs/sam2_ft --epochs 20

Native 1024 is the default: the image-embedding grid, positional encoding and
feature sizes then match the pretrained weights exactly.
"""
import argparse
import contextlib
import io
import json
import math
import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pycocotools import mask as mu
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader, Dataset

class Logger:
    """rank0 专用：同时写 stdout 和日志文件（每行 flush，实时可见）。"""

    def __init__(self):
        self.f = None
        self.enabled = True

    def open(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.f = open(path, 'a')

    def __call__(self, msg):
        if not self.enabled:
            return
        print(msg, flush=True)
        if self.f is not None:
            self.f.write(msg + '\n')
            self.f.flush()


LOG = Logger()

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
BB_FEAT_SIZES = [(256, 256), (128, 128), (64, 64)]  # for 1024; overridden by --size


# --------------------------------------------------------------------------- data
class BoxMaskDataset(Dataset):
    def __init__(self, data_root, ann_file, img_prefix, limit=0, size=1536):
        self.root = data_root
        self.prefix = img_prefix
        with open(os.path.join(data_root, ann_file)) as f:
            coco = json.load(f)
        self.images = {im['id']: im for im in coco['images']}
        self.anns = {}
        for a in coco['annotations']:
            self.anns.setdefault(a['image_id'], []).append(a)
        self.size = int(size)
        self.ids = [i for i in self.images if i in self.anns]
        if limit:
            self.ids = self.ids[:limit]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        iid = self.ids[idx]
        im = self.images[iid]
        path = os.path.join(self.root, self.prefix, os.path.basename(im['file_name']))
        rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        scale = self.size / float(w)
        if self.size != w:
            rgb = cv2.resize(rgb, (self.size, self.size),
                             interpolation=cv2.INTER_LINEAR)
        img = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
        img = torch.from_numpy(img.transpose(2, 0, 1))  # 3,H,W

        boxes, masks = [], []
        for a in self.anns[iid]:
            x, y, bw, bh = a['bbox']
            boxes.append([x * scale, y * scale,
                          (x + bw) * scale, (y + bh) * scale])
            seg = a['segmentation']
            if isinstance(seg, dict) and isinstance(seg['counts'], str):
                m = mu.decode({'size': seg['size'],
                               'counts': seg['counts'].encode()})
            else:
                m = mu.decode(seg)
            m = m.astype(np.uint8)
            if self.size != m.shape[0]:
                m = cv2.resize(m, (self.size, self.size),
                               interpolation=cv2.INTER_NEAREST)
            masks.append(m)
        return dict(img=img, boxes=torch.tensor(boxes, dtype=torch.float32),
                    masks=torch.from_numpy(np.stack(masks)), img_id=iid,
                    size=(self.size, self.size))


def collate(batch):
    assert len(batch) == 1, 'batch size must be 1 image per step'
    return batch[0]


# --------------------------------------------------------------------------- model IO
def image_features(model, img, bb_feat_sizes=None):
    """Frozen image encoder -> (image_embed, high_res_feats)."""
    bb_feat_sizes = bb_feat_sizes or BB_FEAT_SIZES
    with torch.no_grad():
        backbone_out = model.forward_image(img)
        _, vision_feats, _, _ = model._prepare_backbone_features(backbone_out)
        if model.directly_add_no_mem_embed:
            vision_feats[-1] = vision_feats[-1] + model.no_mem_embed
        feats = [f.permute(1, 2, 0).view(1, -1, *sz)
                 for f, sz in zip(vision_feats[::-1], bb_feat_sizes[::-1])][::-1]
    return feats[-1], feats[:-1]


def predict_logits(model, image_embed, high_res, boxes):
    """Box prompts -> low-res mask logits (B,1,256,256)."""
    b = boxes.shape[0]
    box_coords = boxes.reshape(-1, 2, 2)
    box_labels = torch.tensor([[2, 3]], dtype=torch.int, device=boxes.device).repeat(b, 1)
    sparse, dense = model.sam_prompt_encoder(
        points=(box_coords, box_labels), boxes=None, masks=None)
    low_res, iou_pred, _, _ = model.sam_mask_decoder(
        image_embeddings=image_embed,
        image_pe=model.sam_prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse,
        dense_prompt_embeddings=dense,
        multimask_output=False,
        repeat_image=b > 1,
        high_res_features=[f.expand(b, -1, -1, -1) for f in high_res],
    )
    return low_res, iou_pred


# --------------------------------------------------------------------------- losses
def focal_loss(logits, target, alpha=0.25, gamma=2.0):
    p = logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
    p_t = p * target + (1 - p) * (1 - target)
    loss = ce * ((1 - p_t) ** gamma)
    if alpha >= 0:
        a_t = alpha * target + (1 - alpha) * (1 - target)
        loss = a_t * loss
    return loss.mean()


def dice_loss(logits, target, eps=1.0):
    p = logits.sigmoid()
    num = 2 * (p * target).sum(dim=(2, 3)) + eps
    den = p.sum(dim=(2, 3)) + target.sum(dim=(2, 3)) + eps
    return (1 - num / den).mean()


def jitter_boxes(boxes, j, size):
    """Random box perturbation: scale and shift, mimicking detector boxes."""
    if j <= 0:
        return boxes
    w = (boxes[:, 2] - boxes[:, 0]).clamp(min=1)
    h = (boxes[:, 3] - boxes[:, 1]).clamp(min=1)
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    n = boxes.shape[0]
    sw = w * (1 + (torch.rand(n, device=boxes.device) * 2 - 1) * j)
    sh = h * (1 + (torch.rand(n, device=boxes.device) * 2 - 1) * j)
    cx = cx + (torch.rand(n, device=boxes.device) * 2 - 1) * j * w
    cy = cy + (torch.rand(n, device=boxes.device) * 2 - 1) * j * h
    out = torch.stack([cx - sw / 2, cy - sh / 2, cx + sw / 2, cy + sh / 2], dim=1)
    return out.clamp(0, size)


def downsample_masks(masks, size=256):
    m = masks.to(torch.float32).unsqueeze(1)
    return F.interpolate(m, size=(size, size), mode='area').clamp(0, 1)


# --------------------------------------------------------------------------- train / val
def train_one_epoch(model, loader, opt, device, prompt_batch, epoch, log_every,
                    bb_feat_sizes=None, low_res_size=256, rank=0, world=1,
                    box_jitter=0.0, size=1024):
    core = model.module if hasattr(model, 'module') else model
    model.train()
    core.image_encoder.eval()
    tot, n = 0.0, 0
    t0 = time.time()
    for step, batch in enumerate(loader):
        img = batch['img'][None].to(device)
        boxes = batch['boxes'].to(device)
        if box_jitter > 0:
            boxes = jitter_boxes(boxes, box_jitter, size)
        masks = downsample_masks(batch['masks'].to(device), low_res_size)
        image_embed, high_res = image_features(core, img, bb_feat_sizes)
        step_loss = 0.0
        for i in range(0, boxes.shape[0], prompt_batch):
            b = boxes[i:i + prompt_batch]
            t = masks[i:i + prompt_batch]
            logits, _ = predict_logits(core, image_embed, high_res, b)
            loss = focal_loss(logits, t) + dice_loss(logits, t)
            (loss / math.ceil(boxes.shape[0] / prompt_batch)).backward()
            step_loss += float(loss)
        opt.step()
        opt.zero_grad(set_to_none=True)
        tot += step_loss
        n += 1
        if log_every and (step + 1) % log_every == 0:
            sec = (time.time() - t0) / n
            gstep = (step + 1) * world
            total = len(loader) * world
            eta = sec * (len(loader) - step - 1) / 60
            LOG(f'  [ep {epoch+1}] {gstep}/{total} '
                f'({100.0*gstep/max(total,1):4.1f}%) loss {tot/n:.3f} '
                f'| {sec:.2f}s/img | eta {eta:.1f}min')
    return tot / max(n, 1)


def oracle_box_aps(dts, gt_path, img_ids):
    """APs with GT boxes as detections -> pure mask quality on small objects."""
    if not dts:
        return -1.0
    coco_gt = COCO(gt_path)
    coco_dt = coco_gt.loadRes(dts)
    ev = COCOeval(coco_gt, coco_dt, 'segm')
    ev.params.imgIds = sorted(set(img_ids) & set(coco_gt.getImgIds()))
    ev.params.maxDets = [100, 100, 100]
    ev.evaluate(); ev.accumulate()
    with io.StringIO() as f, contextlib.redirect_stdout(f):
        ev.summarize()
    return float(ev.stats[3])          # APs


@torch.no_grad()
def _eval_variant(model, loader, device, prompt_batch, limit, bb_feat_sizes,
                  gt_path, jitter, size):
    model.eval()
    ious, small_ious, dts, seen = [], [], [], []
    for k, batch in enumerate(loader):
        if k >= limit:
            break
        img = batch['img'][None].to(device)
        boxes = batch['boxes'].to(device)
        if jitter > 0:
            boxes = jitter_boxes(boxes, jitter, size)
        masks = batch['masks'].to(device).float()
        image_embed, high_res = image_features(model, img, bb_feat_sizes)
        for i in range(0, boxes.shape[0], prompt_batch):
            b = boxes[i:i + prompt_batch]
            logits, _ = predict_logits(model, image_embed, high_res, b)
            pred = F.interpolate(logits, size=masks.shape[-2:], mode='bilinear',
                                 align_corners=False)[:, 0] > 0
            gt = masks[i:i + prompt_batch] > 0.5
            inter = (pred & gt).sum(dim=(1, 2)).float()
            union = (pred | gt).sum(dim=(1, 2)).float()
            iou = (inter / union.clamp(min=1)).cpu()
            ious.append(iou)
            areas = gt.sum(dim=(1, 2)).cpu()
            small = areas < 1024
            if small.any():
                small_ious.append(iou[small])
            if gt_path:
                for j in range(pred.shape[0]):
                    if not bool(small[j]):
                        continue
                    mm = pred[j].cpu().numpy().astype(np.uint8)
                    rle = mu.encode(np.asfortranarray(mm))
                    rle['counts'] = rle['counts'].decode('utf-8')
                    bb = b[j].tolist()
                    dts.append(dict(image_id=int(batch['img_id']), category_id=1,
                                    bbox=[bb[0], bb[1], bb[2] - bb[0], bb[3] - bb[1]],
                                    score=1.0, segmentation=rle))
                    seen.append(int(batch['img_id']))
    all_iou = float(torch.cat(ious).mean()) if ious else 0.0
    sm = torch.cat(small_ious) if small_ious else None
    return dict(
        iou=all_iou,
        iou_small=float(sm.mean()) if sm is not None else 0.0,
        p50_small=float((sm >= 0.5).float().mean()) if sm is not None else 0.0,
        p75_small=float((sm >= 0.75).float().mean()) if sm is not None else 0.0,
        aps=oracle_box_aps(dts, gt_path, seen) if gt_path else -1.0)


def validate(model, loader, device, prompt_batch, limit=200,
             bb_feat_sizes=None, gt_path=None, jitter=0.0, size=1024):
    """Metrics on GT boxes (mask quality) and on jittered boxes (robustness)."""
    out = {'gt': _eval_variant(model, loader, device, prompt_batch, limit,
                               bb_feat_sizes, gt_path, 0.0, size)}
    if jitter > 0:
        out['jit'] = _eval_variant(model, loader, device, prompt_batch, limit,
                                   bb_feat_sizes, gt_path, jitter, size)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', default='/data/work/img_seg_datasets')
    ap.add_argument('--ann', default='annotations/train.json')
    ap.add_argument('--img-prefix', default='rgb/train')
    ap.add_argument('--val-ann', default='annotations/val.json')
    ap.add_argument('--val-prefix', default='rgb/val')
    ap.add_argument('--val-limit', type=int, default=200)
    ap.add_argument('--size', type=int, default=1024,
                    help='input resolution; keep 1024 to fully reuse SAM2 pretrained weights')
    ap.add_argument('--sam-config', default='configs/sam2.1/sam2.1_hiera_b+.yaml')
    ap.add_argument('--sam-ckpt', default='ckpts/sam2.1_hiera_base_plus.pt')
    ap.add_argument('--log-file', default='',
                    help='default: <out>/train.log (appended, flushed per line)')
    ap.add_argument('--out', default='/data/work/runs/sam2_ft')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--bs', type=int, default=1, help='images per step (must be 1; use DDP for parallelism)')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--wd', type=float, default=0.01)
    ap.add_argument('--prompt-batch', type=int, default=16)
    ap.add_argument('--box-jitter', type=float, default=0.15,
                    help='GT box perturbation during training/validation '
                         '(0 = pure GT boxes)')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--val-every', type=int, default=2)
    ap.add_argument('--log-every', type=int, default=20)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--resume', default=None)
    args = ap.parse_args()

    # ---- DDP (torchrun) ----
    ddp = 'RANK' in os.environ and int(os.environ.get('WORLD_SIZE', 1)) > 1
    if ddp:
        import torch.distributed as dist
        dist.init_process_group('nccl')
        local_rank = int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(local_rank)
        args.device = f'cuda:{local_rank}'
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        rank, world = 0, 1
    os.makedirs(args.out, exist_ok=True)
    LOG.enabled = (rank == 0)
    if rank == 0:
        log_path = args.log_file or os.path.join(args.out, 'train.log')
        LOG.open(log_path)
        LOG(f'==== {time.strftime("%Y-%m-%d %H:%M:%S")} start ====')
        LOG(f'args: {vars(args)}')
        LOG(f'log file: {log_path}')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    from sam2.build_sam import build_sam2
    model = build_sam2(args.sam_config, args.sam_ckpt, device=args.device)
    # 支持非 1024 输入：更新 prompt encoder 的 embedding 尺寸与特征尺寸表
    emb = args.size // model.backbone_stride
    model.sam_prompt_encoder.image_embedding_size = (emb, emb)
    model.sam_image_embedding_size = emb
    model.image_size = args.size
    bb_feat_sizes = [(args.size // 4, args.size // 4),
                     (args.size // 8, args.size // 8),
                     (args.size // 16, args.size // 16)]
    print(f'[size] {args.size} | image embed {emb}x{emb} | feats {bb_feat_sizes}', flush=True)
    for p in model.image_encoder.parameters():
        p.requires_grad = False
    params = list(model.sam_prompt_encoder.parameters()) + \
        list(model.sam_mask_decoder.parameters())
    n_tr = sum(p.numel() for p in params)
    LOG(f'[model] {args.sam_config} | trainable {n_tr/1e6:.2f}M '
        f'(prompt enc + mask dec), image encoder frozen | '
        f'ddp={ddp} world={world}')
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    start_ep = 0
    if args.resume:
        ck = torch.load(args.resume, map_location='cpu')
        model.sam_prompt_encoder.load_state_dict(ck['prompt_encoder'])
        model.sam_mask_decoder.load_state_dict(ck['mask_decoder'])
        start_ep = ck.get('epoch', 0) + 1

    ds = BoxMaskDataset(args.data_root, args.ann, args.img_prefix, args.limit,
                        size=args.size)
    sampler = None
    if ddp:
        from torch.utils.data.distributed import DistributedSampler
        sampler = DistributedSampler(ds, num_replicas=world, rank=rank,
                                     shuffle=True, drop_last=False)
    loader = DataLoader(ds, batch_size=args.bs, sampler=sampler,
                        shuffle=sampler is None,
                        num_workers=args.workers, collate_fn=collate,
                        pin_memory=True, drop_last=False)
    vds = BoxMaskDataset(args.data_root, args.val_ann, args.val_prefix, 0,
                         size=args.size)
    vloader = DataLoader(vds, batch_size=1, shuffle=False, num_workers=2,
                         collate_fn=collate)
    LOG(f'[data] train images {len(ds)} | val images {len(vds)} | '
        f'steps/epoch/rank {len(loader)}')

    # 记录最优 val IoU，用于挑选权重
    best_iou = -1.0

    net = model
    if ddp:
        from torch.nn.parallel import DistributedDataParallel as DDP
        net = DDP(model, device_ids=[int(os.environ['LOCAL_RANK'])],
                  find_unused_parameters=False)

    for ep in range(start_ep, args.epochs):
        if sampler is not None:
            sampler.set_epoch(ep)
        loss = train_one_epoch(net, loader, opt, args.device,
                               args.prompt_batch, ep, args.log_every,
                               bb_feat_sizes, low_res_size=args.size // 4,
                               rank=rank, world=world,
                               box_jitter=args.box_jitter, size=args.size)
        sched.step()
        msg = f'[ep {ep+1}/{args.epochs}] loss {loss:.4f}'
        if (ep + 1) % args.val_every == 0 or ep + 1 == args.epochs:
            met = validate(model, vloader, args.device, args.prompt_batch,
                           args.val_limit, bb_feat_sizes,
                           gt_path=os.path.join(args.data_root, args.val_ann),
                           jitter=args.box_jitter, size=args.size)
            g, jt = met['gt'], met.get('jit', met['gt'])
            iou = jt['aps']                    # 以抖动框 APs 选最优权重
            msg += (f" | gtbAPs {g['aps']:.4f} jitAPs {jt['aps']:.4f}"
                    f" | gtbIoU {g['iou_small']:.3f} jitIoU {jt['iou_small']:.3f}"
                    f" | P50 {g['p50_small']:.2f}/{jt['p50_small']:.2f}"
                    f" | allIoU {g['iou']:.4f}")
            if iou > best_iou:
                best_iou = iou
                torch.save(
                    dict(prompt_encoder=model.sam_prompt_encoder.state_dict(),
                         mask_decoder=model.sam_mask_decoder.state_dict(),
                         epoch=ep, val_iou=iou, args=vars(args)),
                    os.path.join(args.out, 'best_iou.pth'))
                msg += ' *best*'
        msg += f' | lr {opt.param_groups[0]["lr"]:.2e}'
        LOG(msg)
        torch.save(dict(prompt_encoder=model.sam_prompt_encoder.state_dict(),
                        mask_decoder=model.sam_mask_decoder.state_dict(),
                        epoch=ep, args=vars(args)),
                   os.path.join(args.out, 'last.pth'))
    if ddp:
        import torch.distributed as dist
        dist.barrier()
        dist.destroy_process_group()
    LOG(f'[done] {args.out}/last.pth | best_iou {best_iou:.4f}'
        f' -> {args.out}/best_iou.pth')


if __name__ == '__main__':
    main()
