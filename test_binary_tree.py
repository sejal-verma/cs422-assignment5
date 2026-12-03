import torch
import torch.distributed as dist
from algorithms.binary_tree_broadcast import binary_tree_broadcast

def main():
    dist.init_process_group(backend="gloo")
    rank, p = dist.get_rank(), dist.get_world_size()

    n = 1024
    # Root initializes the actual data, other ranks initialize empty buffers
    if rank == 0:
        local = torch.ones((n,)) * 42.0
    else:
        local = torch.zeros((n,))
        
    binary_tree_broadcast(local, rank, p, root=0)

    # Verify all ranks received the root's data
    expected = torch.ones((n,)) * 42.0
    assert torch.equal(local, expected), f"Rank {rank} got wrong result: {local[0]}"

    dist.barrier()
    if rank == 0:
        print(f"Binary Tree Broadcast correct for p={p}", flush=True)
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
