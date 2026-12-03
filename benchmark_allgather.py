import os
import time
import argparse
import torch
import torch.distributed as dist

from algorithms.swing_allgather import swing_allgather
from algorithms.ring_allgather import ring_allgather
from algorithms.recursive_doubling_allgather import recursive_doubling_allgather

ALGOS = {
    "swing": swing_allgather,
    "ring": ring_allgather,
    "recursive_doubling": recursive_doubling_allgather
}

SIZES = [2**k for k in range(10, 25)]
WARMUP = 3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=list(ALGOS.keys()), default=None)
    parser.add_argument("--min-size", type=int, default=2**10)
    parser.add_argument("--max-size", type=int, default=2**24)
    args = parser.parse_args()

    selected_algos = (
        {args.algo: ALGOS[args.algo]}
        if args.algo
        else ALGOS
    )

    dist.init_process_group(backend="gloo")
    rank, p = dist.get_rank(), dist.get_world_size()

    for name, fn in selected_algos.items():
        for nbytes in SIZES:

            # Skip message sizes outside the specified range
            if nbytes < args.min_size or nbytes > args.max_size:
                continue

            if rank == 0:
                print(
                    f"Benchmarking {name}: {p} ranks, {nbytes} bytes",
                    flush=True
                )

            n = nbytes // 4  # float32 elements
            local = torch.full((n,), float(rank), dtype=torch.float32)
            iters = 20 if nbytes <= 2**20 else 5

            for _ in range(WARMUP):
                dist.barrier()
                fn(local, rank, p)

            times = []

            for _ in range(iters):
                dist.barrier()
                t0 = time.perf_counter()

                fn(local, rank, p)

                t = torch.tensor(
                    [time.perf_counter() - t0],
                    dtype=torch.float64
                )

                dist.all_reduce(t, op=dist.ReduceOp.MAX)
                times.append(t.item())

            if rank == 0:
                avg_time = sum(times) / len(times)

                # Save each completed benchmark immediately
                os.makedirs("results", exist_ok=True)

                path = f"results/allgather_{name}.csv"
                new = (
                    not os.path.exists(path)
                    or os.path.getsize(path) == 0
                )

                with open(path, "a") as f:
                    if new:
                        f.write(
                            "algorithm,world_size,bytes_per_rank,seconds\n"
                        )

                    f.write(
                        f"{name},{p},{nbytes},{avg_time}\n"
                    )

                print(
                    f"Completed {name}: {p} ranks, "
                    f"{nbytes} bytes, {avg_time:.6f} seconds",
                    flush=True
                )

    dist.destroy_process_group()


if __name__ == "__main__":
    main()