"""GroupNorm helper shared by LAPIS blocks."""

def _valid_num_groups(channels: int, max_groups: int) -> int:
    """Return the largest valid GroupNorm group count up to max_groups."""
    max_groups = max(int(max_groups), 1)
    channels = int(channels)
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1
