
import argparse
import time

import torch
import torch.distributed as dist

from algorithms.recursive_doubling import recursive_doubling_allgather


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--message-size",
        type=int,
        default=1024,
        help="Message size per rank in bytes"
    )
    args = parser.parse_args()

    # Float32 uses 4 bytes per element
    if args.message_size <= 0 or args.message_size % 4 != 0:
        raise ValueError(
            "Message size must be a positive multiple of 4 bytes"
        )

    # Initialize the Gloo distributed process group
    dist.init_process_group(backend="gloo")

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    # Limit CPU threads per process
    torch.set_num_threads(1)

    try:
        num_elements = args.message_size // 4

        # Each rank starts with a tensor containing its rank number
        local_data = torch.full(
            (num_elements,),
            rank,
            dtype=torch.float32
        )

        # Synchronize all ranks before starting the timer
        dist.barrier()

        start_time = time.perf_counter()

        # Execute recursive doubling
        gathered_data = recursive_doubling_allgather(local_data)

        end_time = time.perf_counter()

        elapsed_time = end_time - start_time

        # Find the maximum completion time across all ranks
        completion_time = torch.tensor(
            [elapsed_time],
            dtype=torch.float64
        )

        dist.all_reduce(
            completion_time,
            op=dist.ReduceOp.MAX
        )

        # Verify that the gathered data is correct
        expected_data = torch.arange(
            world_size,
            dtype=torch.float32
        ).repeat_interleave(num_elements)

        assert torch.equal(gathered_data, expected_data), (
            f"Incorrect AllGather result on rank {rank}"
        )

        print(
            f"Rank {rank}: Correctness test PASSED",
            flush=True
        )

        dist.barrier()

        # Print experiment results once
        if rank == 0:
            print("\nRecursive Doubling AllGather Results")
            print(f"Number of ranks: {world_size}")
            print(f"Message size: {args.message_size} bytes")
            print(f"Communication rounds: {world_size.bit_length() - 1}")
            print(f"Final tensor size: {gathered_data.numel()} elements")
            print(f"Completion time: {completion_time.item() * 1000:.4f} ms")

    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()