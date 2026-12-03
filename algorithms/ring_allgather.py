import torch
import torch.distributed as dist


def ring_allgather(local: torch.Tensor, rank: int,
                   world_size: int) -> torch.Tensor:

    p = world_size
    n = local.numel()

    # Allocate the output buffer and store our own data
    out = torch.empty(p, n, dtype=local.dtype)
    out[rank] = local.flatten()

    # Determine our communication partners
    right = (rank + 1) % p
    left = (rank - 1) % p

    # Circulate data around the ring
    for step in range(p - 1):
        send_idx = (rank - step) % p
        recv_idx = (rank - step - 1) % p

        send_req = dist.isend(out[send_idx], dst=right)
        recv_req = dist.irecv(out[recv_idx], src=left)

        send_req.wait()
        recv_req.wait()

    return out.flatten()