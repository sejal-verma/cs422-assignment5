import torch
import torch.distributed as dist


def binomial_tree_broadcast(tensor, rank, p, root=0):
    """
    Broadcasts a tensor from the root rank to all other ranks
    using a binomial tree topology.
    """
    relative_rank = (rank - root + p) % p
    mask = 1

    while mask < p:
        if relative_rank < mask:
            # Send data to a rank that has not received it yet
            child = relative_rank + mask

            if child < p:
                dst = (child + root) % p
                req_send = dist.isend(tensor, dst=dst)
                req_send.wait()

        elif relative_rank < 2 * mask:
            # Receive data from a rank that already has it
            parent = relative_rank - mask
            src = (parent + root) % p
            req_recv = dist.irecv(tensor, src=src)
            req_recv.wait()

        mask *= 2

    return tensor
