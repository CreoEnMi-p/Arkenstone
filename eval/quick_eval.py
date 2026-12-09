"""Run paired policy games with a fixed seed and emit a JSON report."""

import argparse
import json
import sys
from collections import Counter
from itertools import islice
from math import ceil
from pathlib import Path
from random import Random
from time import perf_counter_ns
from typing import Callable

if __package__ in (None, ""):
    # Permit both `python eval/quick_eval.py` and `python -m eval.quick_eval`.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents import Agent, GreedyAgent, RandomAgent
from engine import Catalog, Rules, WorldState
from engine.catalog_cli import add_catalog_args, load_catalog
from engine.native import NativeBackend, add_backend_arg, load_native
from eval.batch import choose_batch
from features.entities import extract_features
from search.cli import add_search_tuning_args, search_tuning

MAX_STEPS_PER_GAME = 2048
_NATIVE_UPGRADE = "Rebuild the Rust backend with python -m pip install --force-reinstall --no-deps ./rust"
AgentFactory = Callable[[int], Agent]


def quick_eval(
    catalog: Catalog, games: int = 200, seed: int = 42, *,
    contender: AgentFactory = lambda seed: GreedyAgent(), opponent: AgentFactory = RandomAgent,
    names: tuple[str, str] = ("greedy", "random"),
    backend=None, parallel_games: int = 1, double_buffer: bool = False, search_rng: str = "mt19937",
    compile_model: bool = False, unpadding: bool = False, inference_batch: int = 256,
    evaluator_cache: dict | None = None,
) -> dict:
    if games < 2 or games % 2:
        raise ValueError("paired evaluation needs a positive even number of games")
    random = Random(seed)
    results = [dict(wins=0, losses=0, draws=0, games=0) for _ in range(2)]
    first, second = names
    if first == second:
        raise ValueError("paired policies need distinct report names")
    if parallel_games < 1:
        raise ValueError("parallel game count must be positive")
    if search_rng not in ("mt19937", "xoshiro") or (search_rng == "xoshiro" and backend is None):
        raise ValueError("xoshiro search requires the Rust backend")
    if unpadding and (backend is None or not hasattr(backend.module, "encode_batch_into")):
        raise ValueError("--unpadding requires the current Rust backend")
    if unpadding and (compile_model or double_buffer or inference_batch < 1):
        raise ValueError("--unpadding requires a positive inference batch and is incompatible with compilation and double buffering")
    if backend is not None and not hasattr(backend.module.NativeObservation, "solve_endgame"):
        raise RuntimeError(_NATIVE_UPGRADE)
    scores = {first: 0, second: 0}
    turns = 0
    steps = 0
    engine_ns = 0
    policy_ns = 0
    decision_ns = 0
    latencies = {first: [], second: []}
    telemetry = {first: Counter(), second: Counter()}
    search_batches = Counter()
    evaluators = {} if evaluator_cache is None else evaluator_cache
    game_telemetry = []
    game_results = []
    def step(world, policies, action):
        world.step(action)
        for policy in policies:
            if (reuse := getattr(policy, "reuse", None)) is not None:
                reuse.record(action)

    def matches():
        for _ in range(games // 2):
            board_seed, policy_seed = random.getrandbits(64), random.getrandbits(64)
            for contender_seat in range(2):
                world = (WorldState.new(catalog, seed=board_seed) if backend is None else backend.world(board_seed))
                policies = [contender(policy_seed), opponent(policy_seed)]
                if any(getattr(policy, "reuse", None) is not None for policy in policies):
                    if backend is None or not hasattr(backend.module.SearchBatch, "take_reuse"):
                        raise ValueError("tree reuse requires the current Rust backend")
                    if any(getattr(policy, "reuse", None) is not None and (
                        policy.search.plan_prior_weight
                        or getattr(getattr(policy, "neural", policy).model.config, "plan", None) is not None
                    ) for policy in policies):
                        raise ValueError("tree reuse requires native search without plan tokens")
                if unpadding:
                    networks = [getattr(policy, "neural", policy) for policy in policies]
                    torch_policies = [agent for agent in networks if hasattr(agent, "predict_batch")]
                    if not torch_policies or any(not agent.model.config.color_entities or agent.model.config.plan is not None
                                                 for agent in torch_policies):
                        raise ValueError("--unpadding requires PyTorch Color-Attention without plan tokens")
                if contender_seat:
                    policies.reverse()
                labels = (second, first) if contender_seat else (first, second)
                yield board_seed, contender_seat, world, policies, labels

    scheduled = matches()
    while group := list(islice(scheduled, parallel_games)):
        active = [True] * len(group)
        game_policy_ns = Counter()
        for _ in range(MAX_STEPS_PER_GAME):
            start = perf_counter_ns()
            live = [spec for spec, running in zip(group, active, strict=True) if running]
            cases = []
            for _, _, world, policies, _ in live:
                actor, mask = world.active_player, world.legal_mask()
                position = None if backend is None else world.position()
                obs = world.get_observation(actor) if backend is None else None
                cases.append((policies[actor], obs, mask, position))
            ready = perf_counter_ns()
            if backend is None and parallel_games == 1:
                policy, obs, mask, _ = cases[0]
                actions = [policy.select_action(obs, mask)]
            else:
                actions = choose_batch(cases, backend, search_batches, evaluators, double_buffer=double_buffer,
                                       search_rng=search_rng, compile_model=compile_model,
                                       unpadding=unpadding, inference_batch=inference_batch)
            selected = perf_counter_ns()
            # The runner receives the wave's actions together, including when
            # only some of its policies trigger a search.
            latency = selected - ready
            for (board_seed, seat, world, policies, labels), action in zip(live, actions, strict=True):
                actor = world.active_player
                latencies[labels[actor]].append(latency)
                game_policy_ns[board_seed, seat, actor] += latency
                step(world, policies, action)
            engine_ns += ready - start + perf_counter_ns() - selected
            policy_ns += latency
            decision_ns += latency * len(live)
            steps += len(live)
            active = [world.winners is None for _, _, world, _, _ in group]
            if not any(active):
                break
        else:
            board_seed, contender_seat, *_ = next(spec for spec, running in zip(group, active) if running)
            raise RuntimeError(
                f"game exceeded {MAX_STEPS_PER_GAME} micro-steps, seed={board_seed}, contender seat={contender_seat}"
            )
        for board_seed, contender_seat, world, policies, labels in group:
            seat = results[contender_seat]
            seat["games"] += 1
            outcome = "draws" if not world.winners else "wins" if contender_seat in world.winners else "losses"
            seat[outcome] += 1
            game_results.append({"board_seed": board_seed, "contender_seat": contender_seat,
                                 "scores": list(world.scores), "outcome": outcome,
                                 "score_diff": world.scores[contender_seat] - world.scores[1 - contender_seat],
                                 "turns": world.turn})
            scores[first] += world.scores[contender_seat]
            scores[second] += world.scores[1 - contender_seat]
            turns += world.turn
            for actor, (label, policy) in enumerate(zip(labels, policies, strict=True)):
                counts = getattr(policy, "telemetry", None)
                if counts is not None:
                    counts = counts.copy()
                    counts.update(policy_ns=game_policy_ns[board_seed, contender_seat, actor],
                                  player_turns=(world.turn + 1 - actor) // 2)
                    maximum = max(telemetry[label]["max_search_depth"], counts["max_search_depth"])
                    telemetry[label].update(counts)
                    telemetry[label]["max_search_depth"] = maximum
                    game_telemetry.append({"board_seed": board_seed, "policy": label,
                                           "seat": labels.index(label), **dict(counts)})

    wins = sum(seat["wins"] for seat in results)
    draws = sum(seat["draws"] for seat in results)
    def policy_metrics(name):
        timings = sorted(latencies[name])
        counts = telemetry[name]
        total = counts["decisions"] or len(timings)
        return {
            "mean_step_ms": sum(timings) / len(timings) / 1e6,
            "p95_step_ms": timings[ceil(0.95 * len(timings)) - 1] / 1e6,
            "system2_trigger_rate": counts["system2"] / total,
            "endgame_trigger_rate": counts["endgame"] / total,
            "endgame_override_rate": counts["endgame_override"] / total,
            "gumbel_trigger_rate": counts["gumbel"] / total,
            "mean_search_depth": counts["search_depth_sum"] / max(1, counts["search_simulations"]),
            "max_search_depth": counts.get("max_search_depth", 0),
            "tree_reuse_hit_rate": counts["tree_reuse_hits"] / max(1, counts["tree_reuse_searches"]),
            "policy_s_per_turn": (counts["policy_ns"] / counts["player_turns"] / 1e9
                                  if counts["player_turns"] else sum(timings) * 2 / turns / 1e9),
            "trigger_reasons": {key: count for key, count in counts.items() if key.startswith(("gate:", "tactic:"))},
        }

    policies = {name: policy_metrics(name) for name in names}
    primary = first if telemetry[first] or not telemetry[second] else second
    return {
        "seed": seed, "games": games,
        f"{first}_wins": wins, f"{second}_wins": games - wins - draws, "draws": draws,
        f"{first}_win_rate": wins / games, f"{second}_win_rate": (games - wins - draws) / games,
        f"{first}_by_seat": {"first": results[0], "second": results[1]},
        "average_scores": {name: points / games for name, points in scores.items()},
        "average_turns": turns / games, "micro_steps": steps,
        "engine_ms_per_step": engine_ns / steps / 1e6,
        "engine_steps_per_second": steps * 1e9 / engine_ns,
        "policy_ms_per_step": decision_ns / steps / 1e6,
        "amortized_policy_ms_per_step": policy_ns / steps / 1e6,
        **policies[primary], "policy_metrics": policies,
        "game_telemetry": game_telemetry, "game_results": game_results,
        **({"padding_fraction": max(0, search_batches["inference_rows"] - search_batches["leaf_rows"]) /
                                max(1, search_batches["inference_rows"])} if search_batches["inference_rows"] else {}),
        **({"mean_leaf_batch": search_batches["leaf_rows"] / search_batches["leaf_batches"],
            "max_leaf_batch": search_batches["max_leaf_batch"]} if search_batches["leaf_batches"] else {}),
    }


def benchmark_features(catalog: Catalog, seed: int, samples: int, backend=None) -> dict:
    def new_world(seed):
        return WorldState.new(catalog, seed=seed, rules=Rules()) if backend is None else backend.world(seed)

    world = new_world(seed)
    baseline = GreedyAgent()
    elapsed = 0
    for sample in range(samples):
        if world.winners is not None:
            world = new_world(seed + sample)
        if backend is None:
            obs = world.get_observation(world.active_player)
            start = perf_counter_ns()
            extract_features(obs)
            elapsed += perf_counter_ns() - start
            action = baseline.select_action(obs, world.legal_mask())
        else:
            start = perf_counter_ns()
            position = world.position()
            for seat in range(world.rules.player_count):
                position.physics(seat)
            elapsed += perf_counter_ns() - start
            action = position.greedy_action(world.legal_mask().bits)
        world.step(action)
    return {"feature_samples": samples, "feature_ms_per_step": elapsed / samples / 1e6}


def _search_config(args, plan_weight=0.0):
    from search.gumbel import SearchConfig

    return SearchConfig(args.simulations, args.search_depth, **search_tuning(args),
                        turn_depth=args.turn_depth, value_weight=args.value_weight,
                        gumbel_scale=args.gumbel_scale, q_norm=args.q_norm,
                        c_visit=args.c_visit, plan_prior_weight=plan_weight)


def _policy_factory(name: str, checkpoint: Path | None, args: argparse.Namespace, parser: argparse.ArgumentParser,
                    *, plan_weight: float = 0.0) -> tuple[AgentFactory, bool]:
    if plan_weight and name != "hybrid":
        parser.error("a plan prior weight requires a hybrid agent")
    if name in ("random", "greedy"):
        if checkpoint is not None:
            parser.error(f"{name} does not take a checkpoint")
        factory = RandomAgent if name == "random" else lambda seed: GreedyAgent()
        return factory, False
    if checkpoint is None:
        parser.error(f"{name} requires a checkpoint")

    if name == "onnx":
        from nn.onnx_inference import OnnxAgent, OnnxCpuEvaluator

        if args.device != "cpu" or args.amp or args.temperature != 0:
            parser.error("ONNX evaluation requires CPU and temperature 0")
        if args.simulations and args.backend == "python":
            parser.error("ONNX search requires Rust. Use --simulations 0 for a policy-only evaluation")
        if not args.simulations and any((args.progressive_widening, args.tree_reuse, args.endgame_solver,
                                         args.determinization_pool, args.c_scale != 1.0)):
            parser.error("ONNX search tuning requires positive --simulations")
        try:
            evaluator = OnnxCpuEvaluator(checkpoint, threads=args.threads, physics=args.onnx_physics)
            search = _search_config(args) if args.simulations else None
        except (ImportError, ValueError) as error:
            parser.error(str(error))
        def factory(seed):
            return OnnxAgent(evaluator, seed=seed, search=search, endgame=args.endgame,
                             wave_samples=args.wave_samples, dominant_stop=args.dominant_stop)
        return factory, evaluator.config.color_entities

    import torch

    from agents.neural import NeuralAgent
    from nn.checkpoints import load_checkpoint

    torch.set_num_threads(args.threads)
    model, _ = load_checkpoint(checkpoint, args.device)
    if name != "hybrid" and model.config.architecture != name:
        parser.error(f"{checkpoint} is {model.config.architecture}, expected {name}")
    if name == "hybrid":
        from agents.hybrid import HybridAgent
        from search.gate import GateConfig

        search = _search_config(args, plan_weight)
        gate = GateConfig(args.gate_entropy, args.gate_confidence, args.gate_threat_score,
                          args.gate_threat_probability, args.gate_disagreement)
        def factory(seed):
            neural = NeuralAgent(model, temperature=args.temperature, seed=seed, amp=args.amp)
            return HybridAgent(neural, seed=seed, mode=args.hybrid_mode, endgame=args.endgame, search=search, gate=gate,
                               wave_samples=args.wave_samples, dominant_stop=args.dominant_stop)
    else:
        def factory(seed):
            return NeuralAgent(model, temperature=args.temperature, seed=seed, amp=args.amp)
    return factory, model.config.color_entities


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_catalog_args(parser)
    add_backend_arg(parser)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup-games", type=int, default=0, help="Run separate paired games before timing")
    parser.add_argument("--feature-samples", type=int, default=0)
    parser.add_argument("--output", type=Path)
    policies = ("random", "greedy", "mlp", "entity_attention", "color_attention", "hybrid", "onnx")
    parser.add_argument("--agent-a", choices=policies, default="greedy")
    parser.add_argument("--agent-b", choices=policies, default="random")
    parser.add_argument("--checkpoint-a", type=Path)
    parser.add_argument("--checkpoint-b", type=Path)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--parallel-games", type=int, default=1)
    parser.add_argument("--double-buffer", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--search-rng", choices=("mt19937", "xoshiro"), default="mt19937",
                        help="Search RNG for Rust evaluation (xoshiro uses lazy determinization)")
    parser.add_argument("--wave-samples", type=int, default=1)
    parser.add_argument("--dominant-stop", action="store_true", help="Stop when the selected action is provably fixed")
    parser.add_argument("--compile", action="store_true", help="Compile fixed-width CUDA leaf inference")
    parser.add_argument("--unpadding", action="store_true", help="Pack PyTorch Color-Attention entities for roots and search leaves")
    parser.add_argument("--inference-batch", type=int, default=256)
    parser.add_argument("--onnx-physics", action=argparse.BooleanOptionalAction, default=None,
                        help="Override the physics feature setting for an exported ONNX model")
    parser.add_argument("--profile", action="store_true", help="Report native stage timings")
    parser.add_argument("--amp", action="store_true", help="Use CUDA BF16 autocast")
    parser.add_argument("--hybrid-mode", choices=("system1", "endgame", "gated", "always"), default="gated")
    parser.add_argument("--endgame", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--simulations", type=int, default=16)
    parser.add_argument("--search-depth", type=int, help="Legacy depth cap in micro-steps")
    parser.add_argument("--turn-depth", type=int, help="Depth cap in completed player turns")
    parser.add_argument("--c-visit", type=float, default=50.0)
    add_search_tuning_args(parser, reuse=True)
    for seat in ("a", "b"):
        parser.add_argument(f"--plan-prior-weight-{seat}", type=float, default=0.0,
                            help="Deprecated static search-prior experiment")
    parser.add_argument("--gumbel-scale", type=float, default=0.0)
    parser.add_argument("--value-weight", type=float, default=1.0)
    parser.add_argument("--q-norm", choices=("none", "minmax"), default="none")
    parser.add_argument("--gate-entropy", type=float, default=0.78)
    parser.add_argument("--gate-confidence", type=float, default=0.60)
    parser.add_argument("--gate-threat-score", type=int, default=10)
    parser.add_argument("--gate-threat-probability", type=float, default=0.75)
    parser.add_argument("--gate-disagreement", type=float, default=0.15)
    args = parser.parse_args()
    names = (args.agent_a, args.agent_b)
    has_search = ("hybrid" in names and args.hybrid_mode in ("gated", "always")) or (
        "onnx" in names and args.simulations > 0
    )
    if (args.tree_reuse or args.progressive_widening) and not has_search:
        parser.error("tree reuse and progressive widening require an agent running search")
    if args.endgame_solver and not (has_search or ("hybrid" in names and args.hybrid_mode == "endgame")):
        parser.error("--endgame-solver requires a hybrid or search-enabled ONNX agent")
    if args.feature_samples < 0:
        parser.error("--feature-samples must be >= 0")
    if args.games < 2 or args.games % 2:
        parser.error("--games must be a positive even number")
    if args.warmup_games < 0 or args.warmup_games % 2:
        parser.error("--warmup-games must be a nonnegative even number")
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.parallel_games < 1:
        parser.error("--parallel-games must be positive")
    if args.rust_threads is not None and args.rust_threads < 1:
        parser.error("--rust-threads must be positive")
    if args.amp:
        import torch

        if args.device != "cuda" or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            parser.error("--amp requires a CUDA device with BF16 support")
    catalog, source = load_catalog(args, parser)
    contender, color_a = _policy_factory(args.agent_a, args.checkpoint_a, args, parser,
                                         plan_weight=args.plan_prior_weight_a)
    opponent, color_b = _policy_factory(args.agent_b, args.checkpoint_b, args, parser,
                                        plan_weight=args.plan_prior_weight_b)
    try:
        native = load_native(args.backend, color_entities=color_a or color_b)
    except RuntimeError as error:
        parser.error(str(error))
    backend = None if native is None else NativeBackend(native, catalog, args.rust_threads)
    if args.tree_reuse and backend is None:
        parser.error("--tree-reuse requires the Rust backend")
    if backend is not None and any((args.tree_reuse, args.progressive_widening, args.endgame_solver)):
        if (not hasattr(native.SearchBatch, "tuning")
                or (args.endgame_solver and not hasattr(native.NativeObservation, "root_tactic"))):
            parser.error(_NATIVE_UPGRADE)
    if min(args.wave_samples, args.inference_batch) < 1:
        parser.error("wave samples and inference batch must be positive")
    if args.dominant_stop and args.gumbel_scale != 0:
        parser.error("--dominant-stop requires --gumbel-scale 0")
    experimental = args.compile or args.unpadding or args.wave_samples != 1 or args.dominant_stop
    if experimental and (native is None or not hasattr(native, "SelfPlayPool")):
        parser.error("rebuild the Rust extension to use the experimental inference options")
    if args.compile and (args.device != "cuda" or args.unpadding):
        parser.error("--compile uses dense CUDA input")
    if args.double_buffer and (args.compile or args.unpadding):
        parser.error("--double-buffer uses the original evaluator")
    if "onnx" in (args.agent_a, args.agent_b) and args.simulations and backend is None:
        parser.error("ONNX search requires the Rust backend")
    if args.search_rng == "xoshiro" and backend is None:
        parser.error("--search-rng xoshiro requires the Rust backend")
    if backend is not None:
        if not hasattr(native.NativeObservation, "solve_endgame"):
            parser.error(_NATIVE_UPGRADE)
        if args.profile:
            backend.profile = Counter()
    if names[0] == names[1]:
        names = (f"{names[0]}_a", f"{names[1]}_b")
    evaluator_cache = {}
    options = dict(contender=contender, opponent=opponent, names=names, backend=backend,
                   parallel_games=args.parallel_games, double_buffer=args.double_buffer, search_rng=args.search_rng,
                   compile_model=args.compile, unpadding=args.unpadding, inference_batch=args.inference_batch,
                   evaluator_cache=evaluator_cache)
    try:
        if args.warmup_games:
            quick_eval(catalog, args.warmup_games, args.seed ^ 0x974DA23, **options)
            if backend is not None and backend.profile is not None:
                backend.profile.clear()
        report = quick_eval(catalog, args.games, args.seed, **options)
    except ValueError as error:
        parser.error(str(error))
    if args.warmup_games:
        report["warmup_games"] = args.warmup_games
    report["catalog"] = source
    report["backend"] = "rust" if backend is not None else "python"
    report["parallel_games"] = args.parallel_games
    report["plan_prior_weights"] = [args.plan_prior_weight_a, args.plan_prior_weight_b]
    if {"hybrid", "onnx"} & {args.agent_a, args.agent_b}:
        report["search_tuning"] = dict(search_tuning(args), wave_samples=args.wave_samples,
                                       dominant_stop=args.dominant_stop)
    if backend is not None and backend.profile is not None:
        stages = ("determination_cpu", "step_cpu", "infoset_cpu", "unpack_wall")
        report["native_stage_ms"] = {stage: backend.profile[stage] / 1e6 for stage in stages}
        report["unpack_count"] = backend.profile["unpack_count"]
    if backend is not None and "hybrid" in (args.agent_a, args.agent_b):
        report["search_rng"] = args.search_rng
    if args.feature_samples:
        report.update(benchmark_features(catalog, args.seed, args.feature_samples, backend))
    payload = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
