from . import operators
from dataclasses import dataclass


@dataclass
class Config:
    tnorm = operators.TNorm.minimum
    tconorm = operators.TConorm.maximum
    partition_error_metric = operators.PartitionError.mse