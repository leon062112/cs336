import math
import torch
from torch.optim import Optimizer
from typing import Any

class AdamW(Optimizer):
    def __init__(
        self,
        params,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=1e-2,
    ):
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None

        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError(
                        "AdamW does not support sparse gradients"
                    )
                state = self.state[p]
                # 初始化状态
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(
                        p,
                        memory_format=torch.preserve_format,
                    )
                    state["exp_avg_sq"] = torch.zeros_like(
                        p,
                        memory_format=torch.preserve_format,
                    )

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]

                state["step"] += 1
                step = state["step"]

                # AdamW: decoupled weight decay
                if weight_decay != 0:
                    p.mul_(1 - lr * weight_decay)

                # 一阶矩
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                # 二阶矩
                exp_avg_sq.mul_(beta2).addcmul_(
                    grad,
                    grad,
                    value=1 - beta2,
                )
                # bias correction
                bias_correction1 = 1 - beta1**step
                bias_correction2 = 1 - beta2**step

                m_hat = exp_avg / bias_correction1
                v_hat = exp_avg_sq / bias_correction2

                denom = v_hat.sqrt().add_(eps)

                # 参数更新
                p.addcdiv_(m_hat,denom,value=-lr,)

        return loss


import math


def get_lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
):

    # Linear warmup
    if it <= warmup_iters:
        return max_learning_rate * it / warmup_iters

    # After cosine decay ends
    if it >= cosine_cycle_iters:
        return min_learning_rate

    # Cosine decay
    decay_ratio = (
        (it - warmup_iters)
        / (cosine_cycle_iters - warmup_iters)
    )

    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))

    return (
        min_learning_rate
        + coeff * (max_learning_rate - min_learning_rate)
    )