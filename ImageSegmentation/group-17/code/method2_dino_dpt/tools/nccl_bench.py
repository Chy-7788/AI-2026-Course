"""跨节点 NCCL all-reduce 带宽基准（定位多机通信瓶颈）。"""
import os
import time

import torch
import torch.distributed as dist

def main():
    dist.init_process_group('nccl')
    lr = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(lr)
    rank, world = dist.get_rank(), dist.get_world_size()
    dev = torch.device('cuda', lr)
    if rank == 0:
        print(f'[bench] world_size={world} device={torch.cuda.get_device_name(lr)}')
        print(f'[bench] NCCL {torch.cuda.nccl.version()} | {"IB/Net 由 NCCL 自动选择"}')
    for mb in (64, 256, 456):
        n = mb * 1024 * 1024 // 4
        t = torch.ones(n, dtype=torch.float32, device=dev)
        for _ in range(3):
            dist.all_reduce(t)
        torch.cuda.synchronize()
        dist.barrier()
        t0 = time.time()
        iters = 10
        for _ in range(iters):
            dist.all_reduce(t)
        torch.cuda.synchronize()
        dt = (time.time() - t0) / iters
        bw = mb / 1024.0 / dt
        if rank == 0:
            print(f'[bench] {mb:4d} MB all_reduce: {dt*1000:7.1f} ms -> {bw:6.1f} GB/s')
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
