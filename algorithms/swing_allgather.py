import math
import torch
import torch.distributed as dist


def swing_peer(rank: int, step: int, p: int) -> int:
    rho = (1 - (-2) ** (step + 1)) // 3
    return (rank + rho) % p if rank % 2 == 0 else (rank - rho) % p


def _swing_schedule(p: int):
    """schedule[s][r] = sorted blocks rank r holds BEFORE step s."""
    assert p >= 1 and (p & (p - 1)) == 0, "Swing needs a power-of-2 world size"
    have = [{r} for r in range(p)]
    schedule = []
    for s in range(int(math.log2(p))):
        schedule.append([sorted(h) for h in have])
        new = []
        for r in range(p):
            peer = swing_peer(r, s, p)
            assert swing_peer(peer, s, p) == r
            assert not (have[r] & have[peer])
            new.append(have[r] | have[peer])
        have = new
    assert all(len(h) == p for h in have)
    return schedule


def swing_allgather(local: torch.Tensor, rank: int, world_size: int) -> torch.Tensor:
    """Swing AllGather using isend/irecv. Returns a flat tensor of
    world_size * local.numel() elements, ordered by rank."""
    p = world_size
    n = local.numel()
    schedule = _swing_schedule(p)

    out = torch.empty(p, n, dtype=local.dtype)
    out[rank] = local.flatten()

    for s in range(len(schedule)):
        peer = swing_peer(rank, s, p)
        send_idx = schedule[s][rank]
        recv_idx = schedule[s][peer]

        send_buf = out[send_idx].contiguous()          # copy of my blocks
        recv_buf = torch.empty(len(recv_idx), n, dtype=local.dtype)

        reqs = [dist.isend(send_buf, dst=peer),
                dist.irecv(recv_buf, src=peer)]
        for r in reqs:
            r.wait()

        out[recv_idx] = recv_buf

    return out.flatten()