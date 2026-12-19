"""Build synchronized local microbatches from one shuffled global order."""


def batches_for_rank(order, world, rank):
    """Yield lists of indices for each local update. No training row is padded."""
    if world not in (2, 6) or not 0 <= rank < world:
        raise ValueError("Unexpected launch topology")
    for start in range(0, len(order), 256):
        block = order[start:start + 256]
        if world == 6:
            # Both 256 and 160 end with 16 records shared by six ranks.
            if len(block) not in (160, 256):
                raise ValueError("Unexpected Full tail")
            batches = [block[i+4*rank:i+4*rank+4] for i in range(0, len(block)-16, 24)]
            edges = (0, 4, 8, 10, 12, 14, 16)
            batches.append(block[-16:][edges[rank]:edges[rank+1]])
        else:
            local = block[rank::world]
            batches = [local[i:i+4] for i in range(0, len(local), 4)]
            if len(batches) < (len(block)+7)//8:
                if not batches or len(batches[-1]) != 4:
                    raise ValueError("Unsupported two-rank tail")
                part = batches.pop()
                batches.extend((part[:2], part[2:]))
        yield batches


def schedule(order, world, rank):
    """Return the flat loader sequence and the inclusive ends of global updates."""
    flat, ends = [], set()
    for step, batches in enumerate(batches_for_rank(order, world, rank)):
        n = min(256, len(order)-step*256)
        width = 4*world
        if len(batches) != (n+width-1)//width or not all(1<=len(b)<=4 for b in batches):
            raise ValueError('Incomplete global update')
        flat.extend(batches)
        ends.add(len(flat))
    if len(ends) != (len(order)+255)//256:
        raise ValueError('Invalid number of updates')
    return flat, ends
