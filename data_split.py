import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader, random_split

def build_client_loaders(
    Z: np.ndarray,
    batch_idx: np.ndarray,
    batch_categories,
    train_frac: float = 0.9,
    batch_size: int = 256,
    seed: int = 0,
):
    """
    Build one DataLoader per client (batch).
    Split once and reuse across rounds.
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

        n_train = int(train_frac * len(dataset))
        n_val = len(dataset) - n_train

        generator = torch.Generator().manual_seed(seed)
        train_ds, _ = random_split(dataset, [n_train, n_val], generator=generator)
        
        loader_gen = torch.Generator().manual_seed(seed)
        loaders.append(
            DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=loader_gen,)
        )

    return loaders
