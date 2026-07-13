"""Run the VisionTrain converter with ``python -m visiontrain_converter``."""

import os
import sys
import logging

# Add project root to Python path
sys.path.append(os.getcwd())

from visiontrain_converter.cli import main


if __name__ == "__main__":
    logging.basicConfig(
        level = logging.INFO,
        format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers = [logging.StreamHandler()]
    )
    raise SystemExit(main())
