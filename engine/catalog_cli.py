"""Shared external catalog flags for the command-line tools."""

from argparse import ArgumentParser, Namespace
from pathlib import Path

from .catalog import Catalog

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "tests" / "fixtures"


def add_catalog_args(parser: ArgumentParser) -> None:
    parser.add_argument("--cards", type=Path)
    parser.add_argument("--nobles", type=Path)
    parser.add_argument("--standard-counts", action="store_true", help="Require 40/30/20 cards and ten nobles")


def load_catalog(args: Namespace, parser: ArgumentParser) -> tuple[Catalog, str]:
    if (args.cards is None) != (args.nobles is None):
        parser.error("supply --cards and --nobles together")
    try:
        catalog = Catalog.load(args.cards or FIXTURE_DIR / "cards.json", args.nobles or FIXTURE_DIR / "nobles.json")
        if args.standard_counts:
            catalog.validate_standard_counts()
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return catalog, "external" if args.cards is not None else "synthetic"
