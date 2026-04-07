import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader


def build_client_loaders(
    Z: np.ndarray,
    batch_idx: np.ndarray,
    batch_categories,
    batch_size: int = 256,
    seed: int = 0,
):
    """
    Build one training DataLoader per client (batch).

    Each client uses its full local dataset, and the same client loaders
    are reused across federated rounds.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    loaders = []

    for b in batch_categories:
        mask = batch_idx == b
        Zb = Z[mask]
        bb = batch_idx[mask].astype(np.int64)

        dataset = TensorDataset(
            torch.from_numpy(Zb),
            torch.from_numpy(bb),
        )

        loader_gen = torch.Generator().manual_seed(seed)
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=loader_gen,
        )
        loaders.append(loader)

    return loaders