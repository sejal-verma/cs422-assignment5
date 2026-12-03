import torch
import torch.distributed as dist

def binary_tree_broadcast(tensor, rank, p, root=0):
    """
    Broadcasts a tensor from the root rank to all other ranks using a binary tree topology.
    Assumes root is 0 for tree index calculations.
    """
    requests = []
    
    parent = (rank - 1) // 2
    child_left = 2 * rank + 1
    child_right = 2 * rank + 2
    
    # Non-root nodes must receive data from their parent first
    if rank > 0:
        req_recv = dist.irecv(tensor, src=parent)
        req_recv.wait()  # Must block here to ensure data is received before forwarding
        
    # Send data to children if they exist within the world size
    if child_left < p:
        req_send_l = dist.isend(tensor, dst=child_left)
        requests.append(req_send_l)
    if child_right < p:
        req_send_r = dist.isend(tensor, dst=child_right)
        requests.append(req_send_r)
        
    # Wait for all outbound sends to complete
    for req in requests:
        req.wait()
        
    return tensor
