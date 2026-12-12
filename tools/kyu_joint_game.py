"""Play and replay frozen KengGo move mixtures against Human SL or another rank."""

from contextlib import nullcontext
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import random
import re
from time import monotonic

from kenggo.checkpoints import file_hash, json_hash
from kenggo.go import Game, digest, opponent
from kenggo.rollout_search import RankedPolicy
import kyu_cross_rank_game as cross
from kyu_joint_human import check_human_identity, human_context, make_human


RANKS = frozenset(f"{n}k" for n in range(1, 13))
COMPONENT_DOMAIN = "kyu_joint_component_v1"
JOINT_EXTRA_ARMS = {
    f"direct{width}": {"width": width, "depth": 1, "simulations": width,
                       "exploration_points": 12, "margin_points": 0}
    for width in (5, 8)
}


def validate_recipe(recipe, options):
    if not isinstance(recipe, list) or not recipe:
        raise ValueError("A KengGo move recipe needs at least one weighted rule")
    names = set()
    total = 0
    for entry in recipe:
        if (not isinstance(entry, list) or len(entry) != 2 or not isinstance(entry[0], str)
                or entry[0] not in options or entry[0] in names
                or type(entry[1]) is not int or not 1 <= entry[1] <= 1000):
            raise ValueError("Invalid or duplicate move rule or per-thousand weight")
        names.add(entry[0])
        total += entry[1]
    if total != 1000:
        raise ValueError("Move rule weights must sum to 1000")


def validate_slot(slot, options):
    colors = {"B", "W"}
    if (any(slot[key].keys() != colors for key in ("arms", "recipes", "ranks", "seeds"))
            or any(type(n) is not int or n < 0 for n in slot["seeds"].values())
            or any(rank not in RANKS for rank in slot["ranks"].values())
            or not slot["method"] or not slot["stage"]):
        raise ValueError("Slot needs both player ranks, seeds, rules, a method and a stage")
    first = slot["stronger_color"]
    second = opponent(first)
    if slot["ranks"][first] != slot["stronger"] or slot["ranks"][second] != slot["weaker"]:
        raise ValueError("Slot rank disagrees with color assignment")
    for color, role in slot["arms"].items():
        recipe = slot["recipes"][color]
        if role == "mixture":
            validate_recipe(recipe, options)
        elif role != "human" or recipe is not None:
            raise ValueError("Expected a KengGo recipe or a Human SL player")
    if "human" in slot["arms"].values():
        if (slot["arms"][first] != "mixture" or slot["stronger"] != slot["weaker"]
                or slot["opening_actions"]):
            raise ValueError("Same-rank Human SL games start empty and score from KengGo's side")
    elif int(slot["stronger"][:-1]) >= int(slot["weaker"][:-1]) or len(slot["opening_actions"]) != 8:
        raise ValueError("Cross-rank self-play needs a stronger rank and the dealt eight-ply opening")


def component_for_ply(recipe, seed, ply):
    """Draw from the declared order without consuming either player's action RNG."""
    if recipe is None:
        return "human", None
    if len(recipe) == 1:
        return recipe[0][0], None
    draw = random.Random(json_hash([COMPONENT_DOMAIN, seed, ply])).randrange(1000)
    cumulative = 0
    for component, weight in recipe:
        cumulative += weight
        if draw < cumulative:
            return component, draw
    raise ValueError("Component draw fell outside the recipe")


@dataclass(frozen=True)
class JointGameFactory:
    run_path: str
    freeze_sha256: str
    slots: list[dict]

    def make_worker(self, catalog, policies, referee):
        return JointGameWorker(self.run_path, self.freeze_sha256, catalog, policies, referee, human=None)

    def __call__(self, client):
        if file_hash(Path(self.run_path) / "freeze.json") != self.freeze_sha256:
            raise ValueError("Game factory received the wrong freeze")
        catalog = {s["id"]: s for s in self.slots}
        if not catalog or len(catalog) != len(self.slots):
            raise ValueError("Each game worker needs a nonempty catalog with unique IDs")
        options = JointGameWorker.options_for_game()
        for slot in self.slots:
            validate_slot(slot, options)
        ranks = {s["ranks"][color] for s in self.slots for color in ("B", "W")
                 if s["arms"][color] == "mixture"}
        policies = {rank: RankedPolicy(client, rank) for rank in sorted(ranks)}
        referee = cross.gpu_referee()
        human = None
        try:
            worker = self.make_worker(catalog, policies, referee)
            worker.warm()
            if any("human" in s["arms"].values() for s in self.slots):
                human = make_human()
                worker.human = human
            return worker
        except BaseException:
            try:
                if human is not None:
                    human.close()
            finally:
                referee.close()
            raise


class JointGameWorker(cross.GameWorker):
    schema = "joint_calibration"

    def __init__(self, *args, human):
        super().__init__(*args)
        self.human = human

    @staticmethod
    def options_for_game():
        return cross.GameWorker.options_for_game() | JOINT_EXTRA_ARMS

    def close(self):
        try:
            if self.human is not None:
                self.human.close()
        finally:
            super().close()

    def engine_identity(self):
        return cross._identity(self.referee)

    def warm(self):
        self.engine_identity()
        next(iter(self.policies.values()))(Game.new())

    def identity(self, slot):
        identity = self.engine_identity()
        identity["human"] = self.human.identity() if "human" in slot["arms"].values() else None
        self.check_identity(slot, identity)
        return identity

    @staticmethod
    def check_identity(slot, identity, checkpoint_sha256=cross.CHECKPOINT):
        cross._check_identity(identity, checkpoint_sha256)
        if "human" in slot["arms"].values():
            check_human_identity(identity["human"])
            engines = identity["human"]["pids"]
            if engines["worker"] != identity["pids"]["worker"] or engines["human_engine"] in identity["pids"].values():
                raise ValueError("Human SL process identity differs from the game worker and referee")
        elif identity["human"] is not None:
            raise ValueError("A self-play game recorded a Human SL opponent")

    def choose(self, slot, game, rngs):
        start = monotonic()
        color, ply = game.position.to_play, len(game.moves)
        role, rank, seed = (slot[key][color] for key in ("arms", "ranks", "seeds"))
        component, draw = component_for_ply(slot["recipes"][color], seed, ply)
        if component == "human":
            weights = self.human.probabilities(game, rank)
            action, encoded = cross._sample_policy(weights, rngs[color])
            row = {"ply": ply, "color": color, "rank": rank, "snapshot": game.snapshot,
                   "action": action, "probabilities_f64le": encoded, "network_calls": 1,
                   "human_context": human_context(game, rank), "human_query": dict(self.human.last_query)}
        else:
            row = self.choose_arm(slot, game, rngs, component)
        row.update(arm=role, component=component, component_draw=draw, player_seed=seed,
                   wall_s=monotonic() - start)
        return row

    @staticmethod
    def verify_choice(slot, game, row, rng, settings):
        color = game.position.to_play
        seed = slot["seeds"][color]
        component, draw = component_for_ply(slot["recipes"][color], seed, len(game.moves))
        if (row["player_seed"] != seed or type(row["player_seed"]) is not int or row["component"] != component
                or row["component_draw"] != draw or type(row["component_draw"]) is not type(draw)):
            raise ValueError("Recorded seed or mixture component differs from the schedule")
        if component == "human":
            if row.get("human_context") != human_context(game, slot["ranks"][color]):
                raise ValueError("Human SL context differs from its rank, position or pinned request")
        elif "human_context" in row or "human_query" in row:
            raise ValueError("A KengGo decision contains an unassigned Human SL query")
        if component in ("raw", "human"):
            if "search" in row:
                raise ValueError("A sampled move contains an unassigned search")
            values = cross._verify_sample(game, row, rng, check_legal=True)
            if component == "human":
                query = row["human_query"]
                if (query.keys() != {"response_sha256", "human_policy_sha256", "weights_sha256"}
                        or any(not isinstance(h, str) or not re.fullmatch("[a-f0-9]{64}", h) for h in query.values())
                        or query["weights_sha256"] != digest(values)):
                    raise ValueError("Human SL weights differ from the saved query")
        else:
            if "probabilities_f64le" in row:
                raise ValueError("A search contains an unassigned policy sample")
            cross._verify_search(game, row, settings[component])


def _verify_fault_prefix(directory, slot, receipt, referee, worker_type):
    with gzip.open(directory / "game.json.gz", "rb") as stream:
        record = json.load(stream)
    moves, decisions = record["moves"], record["decisions"]
    openings = slot["opening_actions"]
    played = max(0, len(moves) - len(openings))
    if (len(decisions) != played
            and not (len(decisions) == played + 1 and receipt["failure"]["stage"] == "decision")):
        raise ValueError("A failed game has inconsistent played and attempted decision counts")
    game = Game.new(candidate_color=slot["stronger_color"])
    rngs = {side: random.Random(seed) for side, seed in slot["seeds"].items()}
    options = worker_type.options_for_game()
    for ply, (side, action) in enumerate(moves):
        if ply < len(openings):
            if openings[ply] != action:
                raise ValueError("A failed game departed from its scheduled opening")
        else:
            row = decisions[ply - len(openings)]
            expected = (ply, side, action, slot["ranks"][side], slot["arms"][side], game.snapshot)
            if tuple(row[key] for key in ("ply", "color", "action", "rank", "arm", "snapshot")) != expected:
                raise ValueError("Failed game decision differs from its played prefix")
            worker_type.verify_choice(slot, game, row, rngs[side], options)
        game = game.play(side, action)
    if game.snapshot != record["snapshot"]:
        raise ValueError("Failed game snapshot differs from its actual moves")
    if receipt["identity"] is not None:
        worker_type.check_identity(slot, receipt["identity"])
    if "native.json" in receipt["artifacts"]:
        with cross.gpu_referee() if referee is None else nullcontext(referee) as checker:
            native = json.loads((directory / "native.json").read_bytes())
            if native != cross._native(checker, game):
                raise ValueError("Failed game's saved native prefix differs from replay")


def verify_joint_game(run_path, slot, freeze_sha256, receipt_sha256, referee=None, *, worker_type=JointGameWorker):
    """Replay frozen move decisions and score proofs from originals, without neural inference."""
    if not receipt_sha256:
        raise ValueError("Joint game replay needs the independently held receipt hash")
    validate_slot(slot, worker_type.options_for_game())
    receipt = cross.verify_game(run_path, slot, freeze_sha256, receipt_sha256,
                                referee=referee, worker_type=worker_type)
    if not receipt["verified"]:
        _verify_fault_prefix(cross._folder(run_path, slot), slot, receipt, referee, worker_type)
    return receipt
