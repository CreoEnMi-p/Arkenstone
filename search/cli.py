"""CLI flags shared by Gumbel search entry points."""

SEARCH_TUNING = ("candidates", "auto_candidates", "c_scale", "determinization_pool",
                 "progressive_widening", "tree_reuse", "endgame_solver")


def search_tuning(args):
    return {name: getattr(args, name) for name in SEARCH_TUNING}


def add_search_tuning_args(parser, *, reuse=False) -> None:
    parser.add_argument("--candidates", type=int, help="Explicit root width cap, overrides --auto-candidates")
    parser.add_argument("--auto-candidates", action="store_true",
                        help="Experimental budget-based root cap (6 at 16 sims, 12 at 128)")
    parser.add_argument("--c-scale", type=float, default=1.0,
                        help="Gumbel Q multiplier (0.2 for the calibration experiment)")
    parser.add_argument("--determinization-pool", type=int, default=0, metavar="K",
                        help="Experimental root-local pool of K worlds (0 samples each simulation)")
    parser.add_argument("--progressive-widening", action="store_true",
                        help="Limit expansion of newly revealed cards with a world pool")
    if reuse:
        parser.add_argument("--tree-reuse", action="store_true",
                            help="Reuse compatible own-seat subtree statistics in native Arena games")
    else:
        parser.set_defaults(tree_reuse=False)
    parser.add_argument("--endgame-solver", action="store_true",
                        help="Prove finishes and block public threats in the last three points")
