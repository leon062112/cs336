import torch

def softmax(in_features, dim):
    x = in_features - in_features.max(dim=dim, keepdim=True).values
    exp_x = torch.exp(x)
    return exp_x / exp_x.sum(dim=dim, keepdim=True)


def cross_entropy(inputs, targets):
    # 数值稳定
    shifted = inputs - inputs.max(dim=1, keepdim=True).values

    logsumexp = torch.log(torch.exp(shifted).sum(dim=1, keepdim=True))

    log_probs = shifted - logsumexp

    correct_log_probs = log_probs[torch.arange(inputs.shape[0]),targets]

    return -correct_log_probs.mean()

def gradient_clipping(parameters, max_l2_norm):
    params = [p for p in parameters if p.grad is not None]

    total_norm = torch.sqrt(
        sum(torch.sum(p.grad ** 2) for p in params)
    )

    if total_norm > max_l2_norm:
        scale = max_l2_norm / (total_norm + 1e-6)

        for p in params:
            p.grad.mul_(scale)
