import torch
import pandas as pd
import numpy as np

from data_split import build_client_loaders
from federated import federated_train

def federated_film_adapter(
    Z: np.ndarray,
    batch,
    n_rounds: int = 10,
    local_epochs: int = 2,
    lr: float = 1e-3,
    mu_fedprox: float = 1e-3,
    lambda_batch_emb: float = 1e-2,
    device: str = "cpu",
    seed: int = 0,
    adapter_type: str = "film",
    batch_size = 256,
):
    """
    Apply federated FiLM-style adaptation to any embedding.

    Returns:
        Z_corr: adapted embedding
        model: trained LatentAdapter
    """

    Z = np.asarray(Z, dtype=np.float32)

    # convert user batch labels → categorical → integer codes
    # convert to pandas Series
    batch = pd.Series(batch)

    # force categorical
    batch_cat = batch.astype("category")

    # integer codes for embedding lookup
    batch_idx = batch_cat.cat.codes.to_numpy(dtype=np.int64)

    # number of batches
    n_batches = len(batch_cat.cat.categories)

    client_loaders = build_client_loaders(
        Z,
        batch_idx,
        np.arange(n_batches),
        seed=seed,
        batch_size=batch_size,
    )

    model = federated_train(
        Z=Z,
        batch_idx=batch_idx,
        n_batches=n_batches,
        n_rounds=n_rounds,
        local_epochs=local_epochs,
        lr=lr,
        mu_fedprox=mu_fedprox,
        lambda_batch_emb=lambda_batch_emb,
        device=device,
        client_loaders=client_loaders,
        adapter_type=adapter_type,
    )

    model.eval()
    with torch.no_grad():
        Z_corr = model(
            torch.from_numpy(Z).to(device),
            torch.as_tensor(batch_idx, dtype=torch.long, device=device),
        ).cpu().numpy()

    return Z_corr, model
