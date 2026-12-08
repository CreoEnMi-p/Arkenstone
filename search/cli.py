"""CLI flags shared by Gumbel search entry points."""


def add_search_tuning_args(parser) -> None:
    parser.add_argument("--candidates", type=int, help="Explicit root width cap, overrides --auto-candidates")
    parser.add_argument("--auto-candidates", action="store_true",
                        help="Experimental budget-based root cap (6 at 16 sims, 12 at 128)")
    parser.add_argument("--c-scale", type=float, default=1.0,
                        help="Gumbel Q multiplier (0.2 for the calibration experiment)")
    parser.add_argument("--determinization-pool", type=int, default=0, metavar="K",
                        help="Experimental root-local pool of K worlds (0 samples each simulation)")
