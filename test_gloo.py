import torch
import torch.distributed as dist


def main():
    # Initialize the distributed process group
    dist.init_process_group(backend="gloo")

    # Get the current process rank and total number of processes
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    print(f"Rank {rank} initialized out of {world_size} processes",
          flush=True)

    if world_size < 2:
        if rank == 0:
            print("At least two processes are required.")

        dist.destroy_process_group()
        return

    if rank == 0:
        # Create the tensor that we want to send
        data = torch.tensor([10, 20, 30, 40])

        # Send the tensor to rank 1
        send_request = dist.isend(data, dst=1)
        send_request.wait()

        print(f"Rank 0 sent: {data.tolist()}", flush=True)

    elif rank == 1:
        # Allocate a buffer to receive the tensor
        data = torch.zeros(4, dtype=torch.int64)

        # Receive the tensor from rank 0
        recv_request = dist.irecv(data, src=0)
        recv_request.wait()

        print(f"Rank 1 received: {data.tolist()}", flush=True)

        assert data.tolist() == [10, 20, 30, 40]

    # Wait for all processes to finish
    dist.barrier()

    if rank == 0:
        print("Gloo communication test successful!", flush=True)

    # Clean up the distributed environment
    dist.destroy_process_group()


if __name__ == "__main__":
    main()