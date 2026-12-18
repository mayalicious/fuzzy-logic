import torch
from torch import nn



_EPS = 1e-10


class _MemFunc(nn.Module):
    """Base class of parametric, differentiable membership functions.

    Parameters are stored as a single float64 `nn.Parameter` vector, so they can be handed
    to any `torch.optim` optimiser. Breakpoints are sorted in the forward pass, which keeps
    the function well-formed (a <= b <= c ...) no matter how the optimiser moves them.
    """
    _n_params: int = 0
    _names: str = ''

    def __init__(self, params, inverse: bool = False):
        super().__init__()
        assert len(params) == self._n_params, f'{self._names} must have {self._n_params} elements'
        self.params = nn.Parameter(torch.as_tensor(params, dtype=torch.float64).clone())
        self.inverse = inverse

    @staticmethod
    def _x(x) -> torch.Tensor:
        return torch.as_tensor(x, dtype=torch.float64)

    def __repr__(self):
        values = ', '.join(f'{v:.4g}' for v in self.params.tolist())
        return f'{type(self).__name__}({values}{", inverse" if self.inverse else ""})'


class TriMF(_MemFunc):
    _n_params = 3
    _names = 'abc'

    def forward(self, x):
        x = self._x(x)
        a, b, c = torch.sort(self.params).values
        if self.inverse:
            y_1 = (b - x + _EPS) / (b - a + _EPS)
            y_2 = (x - b + _EPS) / (c - b + _EPS)
            return torch.minimum(torch.maximum(y_1, y_2), torch.ones_like(x))
        y_1 = (x - a + _EPS) / (b - a + _EPS)
        y_2 = (c - x + _EPS) / (c - b + _EPS)
        return torch.maximum(torch.minimum(y_1, y_2), torch.zeros_like(x))


class TrapMF(_MemFunc):
    _n_params = 4
    _names = 'abcd'

    def forward(self, x):
        x = self._x(x)
        a, b, c, d = torch.sort(self.params).values
        if self.inverse:
            y_1 = (b - x + _EPS) / (b - a + _EPS)
            y_3 = (x - c + _EPS) / (d - c + _EPS)
            y = torch.maximum(torch.maximum(y_1, torch.zeros_like(x)), y_3)
            return torch.minimum(y, torch.ones_like(x))
        y_1 = (x - a + _EPS) / (b - a + _EPS)
        y_3 = (d - x + _EPS) / (d - c + _EPS)
        y = torch.minimum(torch.minimum(y_1, torch.ones_like(x)), y_3)
        return torch.maximum(y, torch.zeros_like(x))


class GaussMF(_MemFunc):
    _n_params = 2
    _names = 'ab'

    def forward(self, x):
        x = self._x(x)
        a, b = self.params
        y = torch.exp(-0.5 * ((x - a) / (b.abs() + _EPS)) ** 2)
        return 1 - y if self.inverse else y


def trimf(abc, inverse=False):
    return TriMF(abc, inverse)


def trapmf(abcd, inverse=False):
    return TrapMF(abcd, inverse)


def gaussmf(ab, inverse=False):
    return GaussMF(ab, inverse)
