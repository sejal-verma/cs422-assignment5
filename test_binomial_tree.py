import torch
import torch.distributed as dist
from algorithms.binomial_tree_broadcast import binomial_tree_broadcast


def main():
    dist.init_process_group(backend="gloo")
    rank, p = dist.get_rank(), dist.get_world_size()

    n = 1024

    for root in range(p):
        # Root initializes data, other ranks initialize empty buffers
        if rank == root:
            local = torch.ones((n,)) * 42.0
        else:
            local = torch.zeros((n,))

        binomial_tree_broadcast(local, rank, p, root=root)

        # Verify all ranks received the root's data
        expected = torch.ones((n,)) * 42.0
        assert torch.equal(local, expected), (
            f"Rank {rank} got wrong result for root {root}"
        )

        dist.barrier()

    if rank == 0:
        print(f"Binomial Tree Broadcast correct for p={p}", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
