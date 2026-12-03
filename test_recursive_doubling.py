import torch
import torch.distributed as dist


def recursive_doubling_allgather(local_data, rank, p):

    # Recursive doubling requires a power-of-two number of ranks
    if p <= 0 or (p & (p - 1)) != 0:
        raise ValueError("Number of ranks must be a power of two")

    # Initially, each rank only contains its own data
    gathered_data = local_data.clone()

    # Mask determines the communication partner in each round
    mask = 1

    while mask < p:

        # Find the communication partner using bitwise XOR
        partner = rank ^ mask

        # Allocate space for the incoming data
        recv_buffer = torch.empty_like(gathered_data)

        # Initiate non-blocking receive and send operations
        recv_request = dist.irecv(recv_buffer, src=partner)
        send_request = dist.isend(gathered_data, dst=partner)

        # Wait for both communication operations to complete
        recv_request.wait()
        send_request.wait()

        # Combine the data in ascending rank order
        if rank < partner:
            gathered_data = torch.cat((gathered_data, recv_buffer))
        else:
            gathered_data = torch.cat((recv_buffer, gathered_data))

        # Double the mask to determine the next partner
        mask *= 2

    return gathered_data