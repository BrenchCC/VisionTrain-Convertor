"""Command-line interface for the VisionTrain converter."""

import os
import sys
import json
import argparse
from typing import (
    Any,
    Dict,
    Optional,
    Sequence
)

# Add project root to Python path
sys.path.append(os.getcwd())

from visiontrain_converter.core import ConversionError
from visiontrain_converter.core import audit_source, convert_dataset, validate_dataset


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Optional argument sequence; ``None`` reads ``sys.argv``.

    Returns:
        Parsed command-line namespace.
    """
    parser = argparse.ArgumentParser(
        prog = "visiontrain_converter",
        description = "Convert Hikvision VisionTrain data to standard formats."
    )
    subparsers = parser.add_subparsers(dest = "command", required = True)

    audit_parser = subparsers.add_parser(
        "audit",
        help = "Audit source data without writing converted files."
    )
    audit_parser.add_argument(
        "--source",
        required = True,
        help = "VisionTrain source directory."
    )

    convert_parser = subparsers.add_parser(
        "convert",
        help = "Convert source data into all supported output formats."
    )
    convert_parser.add_argument(
        "--source",
        required = True,
        help = "VisionTrain source directory."
    )
    convert_parser.add_argument(
        "--output",
        required = True,
        help = "New output directory."
    )
    convert_parser.add_argument(
        "--ambiguous-policy",
        choices = ["exclude", "negative", "error"],
        default = "exclude",
        help = "How to handle unlabeled background-marked images."
    )

    validate_parser = subparsers.add_parser(
        "validate",
        help = "Validate an existing converted dataset."
    )
    validate_parser.add_argument(
        "--dataset",
        required = True,
        help = "Converted dataset directory."
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the requested converter command.

    Args:
        argv: Optional argument sequence; ``None`` reads ``sys.argv``.

    Returns:
        Process-compatible status code: zero on success and one on conversion error.
    """
    args = parse_args(argv)
    try:
        if args.command == "audit":
            result = audit_source(args.source)
        elif args.command == "convert":
            result = convert_dataset(
                args.source,
                args.output,
                ambiguous_policy = args.ambiguous_policy
            )
        else:
            result = validate_dataset(args.dataset)
    except ConversionError as error:
        print(f"error: {error}", file = sys.stderr)
        return 1
    _print_json(result)
    return 0


def _print_json(payload: Dict[str, Any]) -> None:
    """Print a JSON result using UTF-8 characters.

    Args:
        payload: JSON-serializable command result.
    """
    print(json.dumps(payload, ensure_ascii = False, indent = 2))
