#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""用相机内参把单通道深度转成 HHA 三通道编码（DA-Fusion 论文就用 HHA）。

HHA = [Horizontal disparity, Height above ground, Angle with gravity]
这里实现的是它的等价物：
    ch0: 深度 Z 的倒数（水平视差，越大越近）
    ch1: 点云到桌面平面的距离（离桌面多高）
    ch2: 表面法向与桌面法向的夹角（顶面≈0，侧面≈90°）

桌面平面用 RANSAC 在点云上估计，不需要额外标注。

用法：
    python make_hha.py --depth /mnt/.../img_seg_datasets/depth \
                       --out   /mnt/.../img_seg_datasets/hha \
                       --splits train,val,test \
                       --k 1911.4,1911.4,511.5,511.5     # fx,fy,cx,cy

    可选 --workers 16 多进程；--limit 100 先跑 100 张做可视化检查。
"""
import argparse
import os
from multiprocessing import Pool

import cv2
import numpy as np

SCALE = 1e-4          # depth_scale_m
HEIGHT_CLIP = 0.02    # 高度通道的物理上限（米），由 main 覆盖


def _to_xyz(depth_m, k, stride=1):
    h, w = depth_m.shape
    fx, fy, cx, cy = k
    us = np.arange(0, w, stride, dtype=np.float32)
    vs = np.arange(0, h, stride, dtype=np.float32)
    uu, vv = np.meshgrid(us, vs)
    z = depth_m[::stride, ::stride]
    x = (uu - cx) * z / fx
    y = (vv - cy) * z / fy
    return np.stack([x, y, z], -1), z


def fit_plane_ransac(pts, thr=0.004, iters=300, rng=None):
    """pts: (N,3) 有效点。返回 (normal, d)，平面方程 n·p + d = 0，n 朝上。"""
    rng = rng or np.random.default_rng(0)
    n_pts = len(pts)
    best_inl, best_n, best_d = -1, None, None
    for _ in range(iters):
        idx = rng.choice(n_pts, 3, replace=False)
        p0, p1, p2 = pts[idx]
        n = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n = n / norm
        d = -n @ p0
        inl = np.abs(pts @ n + d) < thr
        cnt = int(inl.sum())
        if cnt > best_inl:
            best_inl, best_n, best_d = cnt, n, d
    if best_n is None:
        return np.array([0, 1, 0], np.float32), 0.0
    # 用内点做最小二乘精修
    inl = np.abs(pts @ best_n + best_d) < thr
    P = pts[inl]
    if len(P) > 10:
        c = P.mean(0)
        u, s, vt = np.linalg.svd(P - c)
        best_n = vt[-1]
        best_d = -best_n @ c
    # 让法向朝上（y 分量与图像 y 轴一致即可，这里取相机坐标 y 向下 → 取负）
    if best_n[1] > 0:
        best_n = -best_n
        best_d = -best_d
    return best_n.astype(np.float32), float(best_d)


def norm_to_u8(x, mask, lo_p=1, hi_p=99):
    v = x[mask]
    if v.size == 0:
        return np.zeros_like(x, np.uint8)
    lo, hi = np.percentile(v, [lo_p, hi_p])
    if hi - lo < 1e-6:
        hi = lo + 1e-6
    out = np.clip((x - lo) / (hi - lo), 0, 1)
    out[~mask] = 0
    return (out * 255).astype(np.uint8)


def norm_fixed(x, mask, lo, hi):
    """固定物理区间的线性归一化；超出区间的饱和。"""
    out = np.clip((x - lo) / max(hi - lo, 1e-9), 0, 1)
    out[~mask] = 0
    return (out * 255).astype(np.uint8)


def process_one(args):
    src, dst, k = args
    dep = cv2.imread(src, cv2.IMREAD_UNCHANGED)
    if dep is None:
        return f'miss {src}'
    d_m = dep.astype(np.float32) * SCALE
    valid = d_m > 0

    # 用降采样点云拟合桌面（更快更稳）
    pts, _ = _to_xyz(d_m, k, stride=8)
    pv = pts[valid[::8, ::8]]
    if len(pv) > 20000:
        pv = pv[np.random.default_rng(0).choice(len(pv), 20000, replace=False)]
    if len(pv) < 50:
        hha = np.zeros((*d_m.shape, 3), np.uint8)
        cv2.imwrite(dst, hha)
        return f'small {src}'

    n_plane, d_plane = fit_plane_ransac(pv)

    # 全分辨率点云
    xyz, _ = _to_xyz(d_m, k, stride=1)
    height = xyz @ n_plane + d_plane          # 到桌面平面的有符号距离

    # 表面法向（对点云求中心差分）；先平滑深度，抑制量化噪声
    d_s = cv2.GaussianBlur(d_m, (5, 5), 0)
    zx = cv2.Sobel(d_s, cv2.CV_32F, 1, 0, ksize=3)
    zy = cv2.Sobel(d_s, cv2.CV_32F, 0, 1, ksize=3)
    fx, fy, cx, cy = k
    h, w = d_m.shape
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float32),
                         np.arange(h, dtype=np.float32))
    tx = np.stack([zx * (uu - cx) / fx + d_s / fx,
                   zx * (vv - cy) / fy,
                   zx], -1)
    ty = np.stack([zy * (uu - cx) / fx,
                   zy * (vv - cy) / fy + d_s / fy,
                   zy], -1)
    nrm = np.cross(tx, ty)
    nlen = np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = nrm / np.maximum(nlen, 1e-8)
    cosang = np.abs(nrm @ n_plane)
    ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))     # 0..90

    inv_z = np.where(valid, 1.0 / np.maximum(d_m, 1e-6), 0.0)
    inv_z[~valid] = 0

    ch0 = norm_to_u8(inv_z, valid)
    # 高度用固定物理区间：容器壁 6-8cm 会饱和成纯白，
    # 但 0~2cm 内的元件才有足够对比（否则被大物体吃掉动态范围）
    ch1 = norm_fixed(height, valid, 0.0, HEIGHT_CLIP)
    ch2 = norm_fixed(ang, valid, 0.0, 90.0)

    hha = np.stack([ch0, ch1, ch2], -1)
    cv2.imwrite(dst, hha)
    return f'ok {os.path.basename(src)}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--depth', required=True, help='深度根目录（下有 train/val/test）')
    ap.add_argument('--out', required=True, help='HHA 输出根目录')
    ap.add_argument('--splits', default='train,val,test')
    ap.add_argument('--k', default='1910.81,1910.81,511.5,511.5',
                    help='fx,fy,cx,cy；实测全数据集共用（fovy=30°, 1024²）')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--height-clip', type=float, default=0.02,
                    help='高度通道的物理上限（米）；0.02 让 2cm 内的元件有对比')
    ap.add_argument('--limit', type=int, default=0, help='每个 split 只处理前 N 张（调试用）')
    args = ap.parse_args()

    global HEIGHT_CLIP
    HEIGHT_CLIP = args.height_clip
    print(f'K={args.k} | height_clip={HEIGHT_CLIP} m')

    k = tuple(float(x) for x in args.k.split(','))
    jobs = []
    for sp in args.splits.split(','):
        src_dir = os.path.join(args.depth, sp)
        dst_dir = os.path.join(args.out, sp)
        os.makedirs(dst_dir, exist_ok=True)
        files = sorted(f for f in os.listdir(src_dir) if f.endswith('.png'))
        if args.limit:
            files = files[:args.limit]
        for f in files:
            jobs.append((os.path.join(src_dir, f), os.path.join(dst_dir, f), k))
        print(f'{sp}: {len(files)} images')

    with Pool(args.workers) as pool:
        done = 0
        for msg in pool.imap_unordered(process_one, jobs, chunksize=16):
            done += 1
            if done % 500 == 0:
                print(f'  {done}/{len(jobs)}')

    print('done ->', args.out)


if __name__ == '__main__':
    main()
