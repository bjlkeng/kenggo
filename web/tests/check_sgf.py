"""Replay browser exports through the existing Python match reader."""

import json
from pathlib import Path
import subprocess
import sys

from kenggo.go import PASS
from kenggo.match_sgf import replay_match_sgf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
from go_fixtures import CYCLE, cap_actions, ko_patches


def examples():
    board = "".join(ko_patches(triple=True))
    black = [i for i, p in enumerate(board) if p == "B"] + [360]
    white = [i for i, p in enumerate(board) if p == "W"]
    repeated = [p for pair in zip(black, white, strict=True) for p in pair] + CYCLE
    limit = [41, 42, 59, 60, 79, 62, 360, 80] + cap_actions()
    for human in ("B", "W"):
        base = dict(version="scratch-93756-v1", seed=2**32 - 1, human=human, style="soft",
                    rank="6k", moves=[], resigned=False)
        yield base, "playing"
        for style, rank in (("top", "1k"), ("soft", "1k"), ("search", "6k"),
                            ("search", "12k"), ("wide", "12k"), ("wide", "6k"), ("wide", "4k"),
                            ("tuned", "4k"), ("tuned", "6k"), ("five", "12k"), ("eight", "1k")):
            yield dict(base, style=style, rank=rank, moves=[0, 342, 18, 360, PASS]), "playing"
        moves = [1, 0, 19, PASS] if human == "B" else [1, 0, 19]
        yield dict(base, moves=moves, resigned=True), "resolved"
        yield dict(base, moves=[1, 0, 19, PASS, PASS]), "unresolved"
        yield dict(base, moves=repeated if human == "B" else repeated + [PASS]), "truncated"
        n = 800 if human == "B" else 801
        yield dict(base, moves=limit[:n]), "truncated"
        before_passes = limit[:798] + ([341] if human == "W" else [])
        yield dict(base, moves=before_passes + [PASS, PASS]), "unresolved"
        for eyes in (6, 7):
            moves = [a for i in range(PASS) if i not in range(0, 2 * eyes, 2) for a in (i, PASS)]
            yield dict(base, moves=moves + [PASS]), "resolved"


def check():
    cases = list(examples())
    program = """
      import {readFileSync} from 'node:fs'
      import {replay} from './web/src/rules.ts'
      import {exportSgf} from './web/src/sgf.ts'
      const policy = {checkpoint: 'checkpoint', sha256: 'policy', normalizerHash: 'normalizer'}
      const lead = {model: 'model', sha256: 'lead'}
      for (const game of JSON.parse(readFileSync(0, 'utf8')))
        console.log(JSON.stringify(await exportSgf(game, replay(game), policy, lead)))
    """
    lines = subprocess.check_output(
        ["node", "--input-type=module", "-e", program], cwd=ROOT, text=True,
        input=json.dumps([game for game, _ in cases]),
    ).splitlines()
    for (record, status), line in zip(cases, lines, strict=True):
        metadata = {k: record[k] for k in ("human", "rank", "style", "seed", "version")}
        metadata.update(checkpoint="checkpoint", weights="policy", normalizer="normalizer",
                        backend="webgl2", search=False)
        if record["style"] in ("search", "wide", "tuned", "five", "eight"):
            versions = {"tuned": "e4-step-tune-v1", "wide": "e4-wide-locked-v1"}
            metadata.update(search=(record["style"], record["rank"]) != ("search", "12k"),
                            recipe=versions.get(record["style"], "e4-scratch-light-v1"),
                            lead_model="model", lead_weights="lead")
        game = replay_match_sgf(json.loads(line).encode(), expected_metadata=metadata)
        assert game.candidate_color == record["human"] and game.status == status
        assert [m.action for m in game.moves] == record["moves"]
        assert bool(game.outcome and game.outcome.kind == "resignation") == record["resigned"]
        if game.outcome and game.outcome.evidence:
            assert json.loads(game.outcome.evidence)["snapshot"] == game.snapshot
    print(f"Python replay verified {len(cases)} browser SGFs.")


if __name__ == "__main__":
    check()
