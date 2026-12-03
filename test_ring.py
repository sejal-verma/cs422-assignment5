import torch
import torch.distributed as dist
from algorithms.ring_allgather import ring_allgather


def main():
    dist.init_process_group(backend="gloo")
    rank = dist.get_rank()
    p = dist.get_world_size()

    for n in [1, 1024, 65536]:
        local = torch.full((n,), float(rank))

        result = ring_allgather(local, rank, p)

        expected = torch.cat([
            torch.full((n,), float(r))
            for r in range(p)
        ])

        assert torch.equal(result, expected), \
            f"Rank {rank} failed for n={n}, p={p}"

        dist.barrier()

        if rank == 0:
            print(f"PASS: p={p}, n={n}", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()