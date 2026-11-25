"""Checkpoint state selection helpers for LSE initialization."""

VALID_INIT_SCOPES = ("full", "representation")


def select_initial_state_dict(state_dict, scope):
    """Select all parameters or representation parameters from a checkpoint."""
    if scope not in VALID_INIT_SCOPES:
        raise ValueError(f"Unsupported initialization scope: {scope}")

    if scope == "full":
        return dict(state_dict), ()

    excluded = tuple(sorted(key for key in state_dict if key.startswith("match_head.")))
    selected = {key: value for key, value in state_dict.items() if key not in excluded}
    return selected, excluded
