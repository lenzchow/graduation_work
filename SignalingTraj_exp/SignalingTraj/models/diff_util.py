import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import Counter

def std_normal(size, device=None):
    """
    Generate the standard Gaussian variable of a certain size
    """

    return torch.normal(0, 1, size=size, device=device)

def graph_constraint_loss(x0_hat, station_embeddings, adjacency, top_k=8, temperature=0.1):
    """Penalize probability mass assigned to station transitions absent from the training graph."""
    station_scores = torch.einsum(
        "btf,nf->btn",
        F.normalize(x0_hat, dim=-1),
        F.normalize(station_embeddings, dim=-1),
    )
    k = min(top_k, station_embeddings.size(0))
    candidate_scores, candidate_indices = station_scores.topk(k, dim=-1)
    candidate_probs = torch.softmax(candidate_scores / temperature, dim=-1)

    source = candidate_indices[:, :-1, :]
    destination = candidate_indices[:, 1:, :]
    edge_weights = adjacency[source.unsqueeze(-1), destination.unsqueeze(-2)]
    valid_edges = edge_weights > 0.5
    pair_probs = candidate_probs[:, :-1, :].unsqueeze(-1) * candidate_probs[:, 1:, :].unsqueeze(-2)
    return (pair_probs * (~valid_edges).to(pair_probs.dtype)).sum(dim=(-2, -1)).mean()


def diff_forward_x0_constraint(net, x, diffusion_hyperparams, SE, spatial_A_trans):
    """Train the denoiser and penalize probability mass on transitions absent from the graph."""
    _dh = diffusion_hyperparams
    T, Alpha_bar = _dh["T"], _dh["alpha_bar"]
    batch_size = x.shape[0]
    diffusion_steps = torch.randint(T, size=(batch_size, 1, 1), device=x.device)
    noise = std_normal(x.shape, device=x.device)

    noisy_x = torch.sqrt(Alpha_bar[diffusion_steps]) * x + torch.sqrt(
        1 - Alpha_bar[diffusion_steps]
    ) * noise
    predicted_noise = net(noisy_x, diffusion_steps.view(batch_size, 1))

    mse = nn.MSELoss()
    noise_loss = mse(predicted_noise, noise)
    x0_hat = (
        noisy_x - torch.sqrt(1 - Alpha_bar[diffusion_steps]) * predicted_noise
    ) / torch.sqrt(Alpha_bar[diffusion_steps])
    reconstruction_loss = mse(x0_hat, x)
    constraint_loss = graph_constraint_loss(x0_hat, SE, spatial_A_trans)

    return noise_loss, constraint_loss, reconstruction_loss


def cal_x0_from_noise_ddpm(net, diffusion_hyperparams, batchsize, length,  feature):
    _dh = diffusion_hyperparams
    T, Alpha_bar, Alpha = _dh["T"], _dh["alpha_bar"], _dh["alpha"]
    
    diff_input = std_normal((batchsize, length, feature), device=next(net.parameters()).device)
    
    with torch.no_grad():
        for t in range(T-1, -1, -1):
            
            predict_noise = net(diff_input, t)  
            
            coeff1 = 1 / (Alpha[t] ** 0.5)
            coeff2 = (1 - Alpha[t]) / ((1 - Alpha_bar[t]) ** 0.5)
            diff_input = coeff1 * (diff_input - coeff2 * predict_noise)
            
            if t>0:
                noise = std_normal(diff_input.shape, device=diff_input.device)
                sigma = ( (1 - Alpha_bar[t-1]) / (1 - Alpha_bar[t]) * (1 - Alpha[t]) ) ** 0.5
                diff_input += sigma * noise
                
    return diff_input
