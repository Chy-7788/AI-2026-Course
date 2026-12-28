# -*- coding: utf-8 -*-
"""修复 mmcv batched_nms 在 AMP(half) 下的 dtype 冲突。

报错：
    scores_after_nms[mask[keep]] = dets[:, -1]
    RuntimeError: Index put requires the source and destination dtypes match,
                  got Half for the destination and Float for the source.

原因：scores.new_zeros(...) 继承了 half dtype，而 dets 是 float32。
做法：在 batched_nms 函数体开头插入 `scores = scores.float()`。

运行（每个 conda 环境只跑一次）：
    python patch_mmcv_nms.py
"""
import pathlib
import shutil

TARGET = pathlib.Path(
    '/root/miniconda3/envs/mmdet2/lib/python3.10/site-packages/mmcv/ops/nms.py')


def main():
    if not TARGET.exists():
        raise SystemExit(f'找不到 {TARGET}，请按实际 conda 路径修改 TARGET')

    src = TARGET.read_text()
    if 'scores = scores.float()  # [amp-fix]' in src:
        print('已打过补丁，无需重复')
        return

    lines = src.splitlines(keepends=True)
    start = None
    for i, ln in enumerate(lines):
        if ln.lstrip().startswith('def batched_nms('):
            start = i
            break
    if start is None:
        raise SystemExit('未找到 def batched_nms(，请手动检查')

    end = None
    for j in range(start, start + 30):
        if lines[j].rstrip().endswith(':'):
            end = j
            break
    if end is None:
        raise SystemExit('未找到函数签名结束行')

    if 'scores = scores.float()' in lines[end + 1]:
        print('已有 cast，跳过')
        return

    backup = TARGET.with_suffix('.py.bak')
    shutil.copy(TARGET, backup)
    lines.insert(end + 1, '    scores = scores.float()  # [amp-fix]\n')
    TARGET.write_text(''.join(lines))
    print(f'patched {TARGET}')
    print(f'backup  {backup}')
    print('插入位置：第', end + 2, '行')


if __name__ == '__main__':
    main()
