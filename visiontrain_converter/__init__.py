"""Public API for VisionTrain dataset conversion."""

import os
import sys

# Add project root to Python path
sys.path.append(os.getcwd())

from visiontrain_converter.cli import main
from visiontrain_converter.core import ConversionError
from visiontrain_converter.core import audit_source, convert_dataset, validate_dataset

__all__ = [
    "ConversionError",
    "audit_source",
    "convert_dataset",
    "main",
    "validate_dataset",
]
