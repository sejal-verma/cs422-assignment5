import os
import time
import argparse
import torch
import torch.distributed as dist
from algorithms.swing_allgather import swing_allgather
from algorithms.ring_allgather import ring_allgather

ALGOS = {"swing": swing_allgather,
         "ring": ring_allgather}   # add the other parts here once created
SIZES = [2**k for k in range(10, 25)]  # 1KB .. 16MB per rank
WARMUP = 3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=list(ALGOS.keys()), default=None)
    args = parser.parse_args()

    selected_algos = (
        {args.algo: ALGOS[args.algo]}
        if args.algo
        else ALGOS
    )
    dist.init_process_group(backend="gloo")
    rank, p = dist.get_rank(), dist.get_world_size()
    rows = []

    for name, fn in selected_algos.items():
        for nbytes in SIZES:
            n = nbytes // 4  # float32 elements
            local = torch.full((n,), float(rank))
            iters = 20 if nbytes <= 2**20 else 5

            for _ in range(WARMUP):
                dist.barrier()
                fn(local, rank, p)

            times = []
            for _ in range(iters):
                dist.barrier()
                t0 = time.perf_counter()
                fn(local, rank, p)
                t = torch.tensor([time.perf_counter() - t0], dtype=torch.float64)
                dist.all_reduce(t, op=dist.ReduceOp.MAX)  # slowest rank
                times.append(t.item())

            if rank == 0:
                rows.append(f"{name},{p},{nbytes},{sum(times) / len(times)}")

    if rank == 0:
        os.makedirs("results", exist_ok=True)
        for algo in selected_algos:
            path = f"results/allgather_{algo}.csv"
            new = not os.path.exists(path)
            with open(path, "a") as f:
                if new:
                    f.write("algorithm,world_size,bytes_per_rank,seconds\n")
                for row in rows:
                    if row.startswith(algo + ","):
                        f.write(row + "\n")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()