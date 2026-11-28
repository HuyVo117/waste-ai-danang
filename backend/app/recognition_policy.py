from collections.abc import Sequence

import torch


NON_WASTE_CLASS = "unsupported_non_waste"


def classify_waste_logits(
    logits: torch.Tensor, classes: Sequence[str], reject_threshold: float
) -> tuple[torch.Tensor, list[str]] | None:
    """Return only waste logits and labels, or None for a rejected image."""
    if NON_WASTE_CLASS not in classes:
        return logits, list(classes)

    negative_index = classes.index(NON_WASTE_CLASS)
    if float(logits.softmax(dim=1)[0, negative_index]) >= reject_threshold:
        return None
    indices = [i for i in range(len(classes)) if i != negative_index]
    return logits[:, indices], [classes[i] for i in indices]
