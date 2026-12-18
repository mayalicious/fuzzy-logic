import torch


# --------------------- #
#   C O N S T A N T S   #
# --------------------- #

_TNORM_STR = 'AND'
_TCONORM_STR = 'OR'


def _t(v):
    return torch.as_tensor(v)


# ----------------- #
#   T - N O R M S   #
# ----------------- #

class TNorm:
    """T-norms for fuzzy logic operations."""

    @staticmethod
    def minimum(a, b):
        return torch.minimum(_t(a), _t(b))

    @staticmethod
    def product(a, b):
        return _t(a) * _t(b)

    @staticmethod
    def lukasiewicz(a, b):
        return torch.clamp(_t(a) + _t(b) - 1, min=0)

    @staticmethod
    def drastic_tnorm(a, b):
        a, b = torch.broadcast_tensors(_t(a), _t(b))
        return torch.where(a >= 1.0, b, torch.where(b >= 1.0, a, torch.zeros_like(a)))

    @staticmethod
    def hamacher(a, b):
        a, b = _t(a), _t(b)
        den = a + b - a * b
        # where den == 0 both inputs are 0, so the t-norm is 0 (also keeps gradients finite)
        safe = torch.where(den == 0, torch.ones_like(den), den)
        return torch.where(den == 0, torch.zeros_like(den), (a * b) / safe)


# --------------------- #
#   T - C O N O R M S   #
# --------------------- #

class TConorm:
    """T-conorms for fuzzy logic operations."""

    @staticmethod
    def maximum(a, b):
        return torch.maximum(_t(a), _t(b))

    @staticmethod
    def probsum(a, b):
        a, b = _t(a), _t(b)
        return a + b - a * b

    @staticmethod
    def boundedsum(a, b):
        return torch.clamp(_t(a) + _t(b), max=1)

    @staticmethod
    def drastic_tconorm(a, b):
        a, b = torch.broadcast_tensors(_t(a), _t(b))
        return torch.where(a <= 0.0, b, torch.where(b <= 0.0, a, torch.ones_like(a)))

    @staticmethod
    def einstein(a, b):
        a, b = _t(a), _t(b)
        return (a + b) / (1 + a * b)


# ----------------------------------- #
#   P A R T I T I O N   E R R O R S   #
# ----------------------------------- #

class PartitionError:
    """Partition-of-unity error for fuzzy sets."""

    @staticmethod
    def mse(mi):
        """Mean Squared Error (MSE) for partition-of-unity error"""
        return torch.mean(torch.square(_t(mi) - 1))
