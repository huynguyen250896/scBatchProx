import torch

def local_loss(
    z,
    batch_idx,
    model,
    global_params,
    mu_fedprox: float,
    lambda_batch_emb: float,
):
    # FiLM adaptation
    z_corr = model(z, batch_idx)

    # latent consistency loss
    loss = (z_corr - z).pow(2).mean()

    # FedProx
    prox = 0.0
    for p, g in zip(model.parameters(), global_params):
        prox += (p - g).pow(2).sum()
    loss = loss + mu_fedprox * prox

    # L2 regularization on adapter
    loss = loss + lambda_batch_emb * (
        model.batch_gamma.weight.pow(2).mean()
        + model.batch_beta.weight.pow(2).mean()
    )

    return loss
