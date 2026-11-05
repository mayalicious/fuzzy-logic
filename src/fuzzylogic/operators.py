import numpy as np


# --------------------- #
#   C O N S T A N T S   #
# --------------------- #

_TNORM_STR = 'AND'
_TCONORM_STR = 'OR'


# ----------------- #
#   T - N O R M S   #
# ----------------- #

class TNorm:
    """T-norms for fuzzy logic operations."""

    @staticmethod
    def minimum(a, b):
        return np.fmin(a, b)

    @staticmethod
    def product(a, b):
        return a * b

    @staticmethod
    def lukasiewicz(a, b):
        return np.fmax(0, a + b - 1)

    @staticmethod
    def drastic_tnorm(a, b):
        if a >= 1.0:
            return b
        elif b >= 1.0:
            return a
        else:
            return 0.0

    @staticmethod
    def hamacher(a, b):
        if a + b == 0:
            return 0.0
        return (a * b) / (a + b - a * b)


# --------------------- #
#   T - C O N O R M S   #
# --------------------- #

class TConorm:
    """T-conorms for fuzzy logic operations."""

    @staticmethod
    def maximum(a, b):
        return np.fmax(a, b)

    @staticmethod
    def probsum(a, b):
        return a + b - a * b

    @staticmethod
    def boundedsum(a, b):
        return np.fmin(1, a + b)

    @staticmethod
    def drastic_tconorm(a, b):
        if a <= 0.0:
            return b
        elif b <= 0.0:
            return a
        else:
            return 1.0

    @staticmethod
    def einstein(a, b):
        return (a + b) / (1 + a * b)


# ----------------------------------- #
#   P A R T I T I O N   E R R O R S   #
# ----------------------------------- #

class PartitionError:
    """Partition-of-unity error for fuzzy sets."""

    @staticmethod
    def mse(mi):
        """Mean Squared Error (MSE) for partition-of-unity error"""
        return np.mean(np.square(mi - 1))
