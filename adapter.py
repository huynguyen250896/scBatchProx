import torch
import torch.nn as nn

class LatentAdapter(nn.Module):
    def __init__(self, latent_dim, n_batches, adapter_type="film"):
        super().__init__()
        self.adapter_type = adapter_type
        self.latent_dim = latent_dim
        self.n_batches = n_batches

        if adapter_type in ["scale", "film"]:
            self.batch_gamma = nn.Embedding(n_batches, latent_dim)
            nn.init.ones_(self.batch_gamma.weight)
            # nn.init.normal_(self.batch_gamma.weight, mean=1.0, std=0.01)
        else:
            self.batch_gamma = None

        if adapter_type in ["shift", "film"]:
            self.batch_beta = nn.Embedding(n_batches, latent_dim)
            nn.init.zeros_(self.batch_beta.weight)
            # nn.init.normal_(self.batch_beta.weight, mean=0.0, std=0.01)
        else:
            self.batch_beta = None

    def forward(self, z, batch_idx):
        if self.adapter_type == "shift":
            beta = self.batch_beta(batch_idx)
            return z + beta

        if self.adapter_type == "scale":
            gamma = self.batch_gamma(batch_idx)
            return gamma * z

        if self.adapter_type == "film":
            gamma = self.batch_gamma(batch_idx)
            beta = self.batch_beta(batch_idx)
            return gamma * z + beta

        raise ValueError(f"Unknown adapter_type: {self.adapter_type}")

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