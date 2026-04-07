import copy
import torch
from tqdm import tqdm
from adapter import LatentAdapter
from loss import local_loss

def federated_round(
    global_model,
    client_loaders,
    mu_fedprox,
    lambda_batch_emb,
    lr,
    local_epochs,
    device,
):
    global_model.to(device)
    global_params = [p.clone().detach() for p in global_model.parameters()]

    client_states = []
    client_sizes = []

    for loader in client_loaders:
        local = copy.deepcopy(global_model).to(device)
        opt = torch.optim.Adam(local.parameters(), lr=lr)

        for _ in range(local_epochs):
            for z, batch_idx in loader:
                z = z.to(device)
                batch_idx = batch_idx.to(device)

                loss = local_loss(
                    z=z,
                    batch_idx=batch_idx,
                    model=local,
                    global_params=global_params,
                    mu_fedprox=mu_fedprox,
                    lambda_batch_emb=lambda_batch_emb,
                )

                opt.zero_grad()
                loss.backward()
                opt.step()

        client_states.append([p.detach().clone() for p in local.parameters()])
        client_sizes.append(len(loader.dataset))

    # FedAvg
    total = sum(client_sizes)
    new_state = copy.deepcopy(global_model.state_dict())

    for i, name in enumerate(new_state):
        new_state[name] = sum(
            cs[i] * w for cs, w in zip(client_states, client_sizes)
        ) / total

    global_model.load_state_dict(new_state)
    return global_model


def federated_train(
    Z,
    batch_idx,
    n_batches,
    n_rounds=7,
    local_epochs=2,
    lr=1e-3,
    mu_fedprox=1e-3,
    lambda_batch_emb=1e-3,
    device="cpu",
    client_loaders=None,
    adapter_type="film",
):
    model = LatentAdapter(Z.shape[1], n_batches, adapter_type=adapter_type).to(device)

    for _ in tqdm(range(n_rounds), desc="Federated rounds"):
        model = federated_round(
            model,
            client_loaders,
            mu_fedprox,
            lambda_batch_emb,
            lr,
            local_epochs,
            device,
        )

    return model