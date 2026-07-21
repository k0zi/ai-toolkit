import math
import torch
from torch.optim import Optimizer
from toolkit.optimizers.optimizer_utils import copy_stochastic, Auto8bitTensor, stochastic_grad_accummulation


class AdEMAMix8bit(Optimizer):
    """
    Pure PyTorch implementation of AdEMAMix (https://arxiv.org/abs/2409.03137) with
    8-bit state storage and stochastic rounding, mirroring the state layout of
    toolkit.optimizers.adam8bit.Adam8bit. Exists so this optimizer type does not
    require bitsandbytes' compiled (CUDA-only) kernels.

    Arguments:
        params (iterable): Iterable of parameters to optimize or dicts defining parameter groups
        lr (float): Learning rate (default: 1e-3)
        betas (tuple): (beta1, beta2, beta3) - fast EMA, variance, and slow EMA coefficients
        alpha (float): Mixing coefficient for the slow EMA term (default: 5.0)
        eps (float): Term added to denominator to improve numerical stability (default: 1e-8)
        weight_decay (float): Decoupled (AdamW style) weight decay coefficient (default: 0)
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999, 0.9999), alpha=5.0,
                 eps=1e-8, weight_decay=0):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        for i, beta in enumerate(betas):
            if not 0.0 <= beta < 1.0:
                raise ValueError(f"Invalid beta parameter at index {i}: {beta}")

        defaults = dict(lr=lr, betas=betas, alpha=alpha, eps=eps, weight_decay=weight_decay)
        super(AdEMAMix8bit, self).__init__(params, defaults)

        self.is_stochastic_rounding_accumulation = False

        for group in self.param_groups:
            for param in group['params']:
                if param.requires_grad and param.dtype != torch.float32:
                    self.is_stochastic_rounding_accumulation = True
                    param.register_post_accumulate_grad_hook(
                        stochastic_grad_accummulation
                    )

    @property
    def supports_memory_efficient_fp16(self):
        return False

    @property
    def supports_flat_params(self):
        return True

    def step_hook(self):
        if not self.is_stochastic_rounding_accumulation:
            return
        for group in self.param_groups:
            for param in group['params']:
                if param.requires_grad and hasattr(param, "_accum_grad"):
                    param.grad = param._accum_grad
                    del param._accum_grad

    @torch.no_grad()
    def step(self, closure=None):
        self.step_hook()

        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            beta1, beta2, beta3 = group['betas']
            alpha = group['alpha']
            eps = group['eps']
            lr = group['lr']
            decay = group['weight_decay']

            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad.data.to(torch.float32)
                p_fp32 = p.clone().to(torch.float32)

                state = self.state[p]

                if len(state) == 0:
                    state['step'] = 0
                    # fast EMA of gradients
                    state['m1'] = Auto8bitTensor(torch.zeros_like(p_fp32.data).detach())
                    # EMA of squared gradients (variance)
                    state['v'] = Auto8bitTensor(torch.zeros_like(p_fp32.data).detach())
                    # slow EMA of gradients
                    state['m2'] = Auto8bitTensor(torch.zeros_like(p_fp32.data).detach())

                m1 = state['m1'].to(torch.float32)
                v = state['v'].to(torch.float32)
                m2 = state['m2'].to(torch.float32)

                state['step'] += 1
                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']

                m1.mul_(beta1).add_(grad, alpha=1 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                # slow EMA is intentionally not bias-corrected, per the AdEMAMix paper
                m2.mul_(beta3).add_(grad, alpha=1 - beta3)

                # decoupled weight decay
                if decay != 0:
                    p_fp32.data.mul_(1 - lr * decay)

                denom = (v.sqrt() / math.sqrt(bias_correction2)).add_(eps)
                numerator = m1 / bias_correction1 + alpha * m2

                p_fp32.data.addcdiv_(numerator, denom, value=-lr)

                state['m1'] = Auto8bitTensor(m1)
                state['v'] = Auto8bitTensor(v)
                state['m2'] = Auto8bitTensor(m2)

                copy_stochastic(p.data, p_fp32.data)

        return loss

    def state_dict(self):
        state_dict = super().state_dict()
        for param_id, param_state in state_dict['state'].items():
            for key, value in param_state.items():
                if isinstance(value, Auto8bitTensor):
                    param_state[key] = {
                        '_type': 'Auto8bitTensor',
                        'state': value.state_dict()
                    }
        return state_dict

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        for param_id, param_state in self.state.items():
            for key, value in param_state.items():
                if isinstance(value, dict) and value.get('_type') == 'Auto8bitTensor':
                    param_state[key] = Auto8bitTensor(value['state'])
