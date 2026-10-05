import torch
import torchvision


def blur(psfs, p):
    return torchvision.transforms.GaussianBlur(p['blur_kernel'], sigma=p['blur_sigma'])(psfs.unsqueeze(0)).squeeze(0)


def poisson(x):
    return x + torch.sqrt(x) * torch.randn_like(x)


def gram(psfs):
    v = torch.nn.functional.normalize(psfs.flatten(1), p=2, dim=1)
    return v @ v.t()


def gram_loss(psfs, p, noise=True):
    x = blur(psfs, p)
    if noise:
        x = poisson(x)
    G = gram(x)
    i, k = torch.triu_indices(len(G), len(G), offset=1)
    s = G[i, k].clone()
    s[s > p['retire']] = 10.
    return p['sigma_G'] * torch.logsumexp(-s / p['sigma_G'], dim=0)
