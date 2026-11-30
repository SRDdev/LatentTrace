"""Self-contained raw-activation triplet interpretability pipeline for SigLIP 2.

This subpackage is strictly isolated from SAE / superposition / bundle modules.
"""

from .schema import (
    CONDITIONS,
    DatasetValidationReport,
    TripletRecord,
)

__all__ = [
    "CONDITIONS",
    "DatasetValidationReport",
    "TripletRecord",
]
