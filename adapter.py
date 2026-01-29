import torch
import torch.nn as nn

class LatentAdapter(nn.Module):
    def __init__(self, latent_dim, n_batches):
        super().__init__()
        self.batch_gamma = nn.Embedding(n_batches, latent_dim)
        self.batch_beta = nn.Embedding(n_batches, latent_dim)

        nn.init.ones_(self.batch_gamma.weight)
        nn.init.zeros_(self.batch_beta.weight)

    def forward(self, z, batch_idx):
        return self.batch_gamma(batch_idx) * z + self.batch_beta(batch_idx)

    @torch.no_grad()
    def get_latent_representation(self, Z, batch_idx, device=None):
        """
        Apply the trained adapter to a full embedding matrix.

        Parameters
        ----------
        Z : np.ndarray or torch.Tensor
            Base embedding of shape (n_cells, latent_dim)
        batch_idx : np.ndarray or torch.Tensor
            Batch indices of shape (n_cells,)
        device : str or torch.device, optional

        Returns
        -------
        np.ndarray
            Adapted embedding of shape (n_cells, latent_dim)
        """
        self.eval()

        if device is not None:
            self.to(device)

        if not torch.is_tensor(Z):
            Z = torch.from_numpy(Z)
        if not torch.is_tensor(batch_idx):
            # batch_idx = torch.from_numpy(batch_idx)
            batch_idx = torch.as_tensor(batch_idx, dtype=torch.long, device=device)

        Z = Z.to(next(self.parameters()).device)
        batch_idx = batch_idx.to(Z.device)

        Z_corr = self(Z, batch_idx)
        return Z_corr.cpu().numpy()
