"""Optional native engine and lossless translation at the Python policy boundary."""

from importlib import import_module
from random import Random
from time import perf_counter_ns

from .actions import LegalMask
from .state import ActorObservation, Payment, Phase, PlayerObservation, ReserveObservation, Rules

BACKENDS = ("auto", "rust", "python")
NATIVE_API_VERSION = 3
COLOR_ENCODING_VERSION = 1
_COLOR_UPGRADE = "Color entities require arkenstone-native >= 0.3.2. Update with python -m pip install --upgrade ./rust"
_PHASES = tuple(Phase)
_PHASE_INDEX = {phase: index for index, phase in enumerate(_PHASES)}


def add_backend_arg(parser) -> None:
    parser.add_argument("--backend", choices=BACKENDS, default="auto",
                        help="Use the native extension when installed (explicit rust requires it)")
    parser.add_argument("--rust-threads", type=int, help="Rayon worker threads for native encoding and search")


def load_native(backend, *, color_entities=False):
    if backend == "python":
        return None
    try:
        module = import_module("_arkenstone_native")
    except ModuleNotFoundError as exc:
        if exc.name != "_arkenstone_native":
            raise
        if backend == "rust":
            raise RuntimeError("Rust backend is missing. Install it with python -m pip install ./rust") from exc
        return None
    if getattr(module, "API_VERSION", None) == NATIVE_API_VERSION:
        if not color_entities or getattr(module, "COLOR_ENCODING_VERSION", None) == COLOR_ENCODING_VERSION:
            return module
        if backend == "rust":
            raise RuntimeError(_COLOR_UPGRADE)
        return None
    if backend == "rust":
        raise RuntimeError("Rust backend API is out of date. Update it with python -m pip install --upgrade ./rust")
    return None


class NativeBackend:
    def __init__(self, module, catalog, threads=None):
        self.module = module
        self.catalog = catalog
        self.profile = None
        if threads is not None:
            module.configure_threads(threads)
        self._cards = {card.id: index for index, card in enumerate(catalog.cards)}
        self._nobles = {noble.id: index for index, noble in enumerate(catalog.nobles)}
        self._catalog = module.NativeCatalog(
            [(c.id, c.level, c.points, c.color, c.cost) for c in catalog.cards],
            [(n.id, n.points, n.requirements) for n in catalog.nobles],
        )

    def world(self, seed, rules=Rules(), first_player=0):
        if rules.splendor_zero_v1:
            raise ValueError("Splendor-Zero V1 rules require the Python engine")
        world = self.module.NativeWorld(self._catalog, Random(seed).getstate()[1], rules.player_count,
                                        rules.target_points, first_player)
        return NativeWorld(self, world, rules)

    def pack(self, obs):
        if obs.rules.splendor_zero_v1:
            raise ValueError("Splendor-Zero V1 rules require the Python engine")
        board = (
            obs.rules.target_points, obs.bank,
            [self._cards[c.id] if c is not None else None for c in obs.market], obs.deck_sizes,
            [self._nobles[n.id] if n is not None else None for n in obs.nobles],
            (obs.viewer, obs.first_player, obs.active_player, obs.turn),
            _PHASE_INDEX[obs.phase], (obs.payment.action, obs.payment.tokens) if obs.payment is not None else None,
            obs.consecutive_passes, obs.winners,
        )
        players = [
            (p.tokens, p.bonuses, [self._cards[c.id] for c in p.purchased],
             [(r.level, self._cards[r.card.id] if r.card is not None else None, r.hidden) for r in p.reserves],
             [self._nobles[n.id] for n in p.nobles], p.score)
            for p in obs.players
        ]
        return self.module.NativeObservation(self._catalog, (board, players))

    def unpack(self, observation):
        start = perf_counter_ns() if self.profile is not None else None
        (target, bank, market, deck_sizes, nobles, (viewer, first, active, turn),
         phase, payment, passes, winners), players = observation.to_wire()
        cards, nobles_by_id = self.catalog.cards, self.catalog.nobles
        views = tuple(PlayerObservation(
            tuple(tokens), tuple(bonuses), tuple(cards[index] for index in purchased),
            tuple(ReserveObservation(level, cards[card] if card is not None else None, hidden)
                  for level, card, hidden in reserves),
            tuple(nobles_by_id[index] for index in claimed), score,
        ) for tokens, bonuses, purchased, reserves, claimed, score in players)
        result = ActorObservation(
            self.catalog, Rules(len(views), target), viewer, active, first, turn, _PHASES[phase],
            tuple(cards[index] if index is not None else None for index in market), tuple(deck_sizes),
            tuple(nobles_by_id[index] if index is not None else None for index in nobles),
            tuple(bank), views, None if payment is None else Payment(payment[0], tuple(payment[1])),
            passes, None if winners is None else tuple(winners),
        )
        if start is not None:
            self.profile["unpack_wall"] += perf_counter_ns() - start
            self.profile["unpack_count"] += 1
        return result

    def sample(self, obs, rng):
        version, state, gaussian = rng.getstate()
        world, advanced = self.pack(obs).sample(state)
        rng.setstate((version, tuple(advanced), gaussian))
        return NativeWorld(self, world, obs.rules)

    @property
    def supports_color_entities(self):
        return getattr(self.module, "COLOR_ENCODING_VERSION", None) == COLOR_ENCODING_VERSION

    def encoding_options(self, color_entities):
        if not color_entities:
            return {}
        if not self.supports_color_entities:
            raise RuntimeError(_COLOR_UPGRADE)
        return {"color_entities": True}

    def encode(self, observations, masks, physics, *, color_entities=False):
        start = perf_counter_ns() if self.profile is not None else None
        positions = [(obs, mask.bits) for obs, mask in zip(observations, masks, strict=True)]
        arrays = self.module.encode_batch(positions, physics, **self.encoding_options(color_entities))
        if start is not None:
            self.profile["root_encoding_wall"] += perf_counter_ns() - start
        return arrays

    def encode_into(self, positions, tokens, masks, physics, *, color_entities=False):
        start = perf_counter_ns() if self.profile is not None else None
        self.module.encode_batch_into(positions, tokens, masks, physics, **self.encoding_options(color_entities))
        if start is not None:
            self.profile["root_encoding_wall"] += perf_counter_ns() - start


class NativeWorld:
    def __init__(self, backend, world, rules):
        self.backend = backend
        self._world = world
        self.rules = rules

    @property
    def active_player(self):
        return self._world.active_player

    @property
    def turn(self):
        return self._world.turn

    @property
    def winners(self):
        winners = self._world.winners
        return None if winners is None else tuple(winners)

    @property
    def scores(self):
        return tuple(self._world.scores)

    def legal_mask(self):
        return LegalMask(self._world.legal_mask())

    def inventory_is_valid(self):
        return self._world.inventory_is_valid()

    def position(self, player_id=None):
        return self._world.observation(player_id)

    def get_observation(self, player_id):
        return self.backend.unpack(self.position(player_id))

    def step(self, action):
        self._world.step(action)
