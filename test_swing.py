import torch
import torch.distributed as dist
from algorithms.swing_allgather import swing_allgather


def main():
    dist.init_process_group(backend="gloo")
    rank, p = dist.get_rank(), dist.get_world_size()

    n = 1024
    local = torch.full((n,), float(rank))
    result = swing_allgather(local, rank, p)

    expected = torch.cat([torch.full((n,), float(r)) for r in range(p)])
    assert torch.equal(result, expected), f"Rank {rank} got wrong result"

    dist.barrier()
    if rank == 0:
        print(f"Swing AllGather correct for p={p}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()