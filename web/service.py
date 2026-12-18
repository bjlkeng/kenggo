"""Transient rules sessions for local browser games. Run one ASGI worker."""

from collections import OrderedDict
from pathlib import Path
from secrets import token_urlsafe
from threading import Lock
from typing import Annotated, Literal
import json
import subprocess

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from kenggo.adjudication import adjudicate
from kenggo.encoding import Context, apply_normalizer, encode
from kenggo.go import ACTION_LIMIT, PASS, Game, IllegalMove
from kenggo.match_sgf import export_match_sgf

DIST = Path(__file__).resolve().parents[1] / "dist/play"
POLICY = json.loads((DIST / "policy.json").read_text())
LEAD = json.loads((DIST / "lead.json").read_text())
if POLICY["checkpoint"] != "73c56a9961bae458423646cef66e55ead8c804d8861956ebece16ffe4173fb95":
    raise RuntimeError("Rebuild the browser policy for the selected checkpoint")

Color = Literal["B", "W"]
Action = Annotated[int, Field(ge=0, le=PASS)]


class Record(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    version: Literal["scratch-93756-v1"]
    human: Color
    rank: str = Field(pattern=r"^([1-9]|1[0-2])k$")
    style: Literal["soft", "top", "search", "five", "eight"]
    seed: int = Field(ge=0, lt=2**32)
    moves: list[Action] = Field(max_length=ACTION_LIMIT + 1)
    resigned: bool


class Root(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    session: str
    ply: int
    color: Color


class Turn(Root):
    action: Action | Literal["resign"]


class Search(Root):
    actions: list[Action] = Field(min_length=1, max_length=8)


def finish(game):
    if game.status == "pending_adjudication":
        game, _ = adjudicate(game)
    return game


def replay(record):
    game = Game.new(candidate_color=record.human)
    for action in record.moves:
        game = game.play(game.position.to_play, action)
    return finish(game.resign(record.human) if record.resigned else game)


def frame(position):
    return {"board": "".join(position.board), "turn": position.to_play,
            "captures": {"B": position.captured_white, "W": position.captured_black}}


def view(game, rank):
    position = game.position
    data = {"ply": len(game.moves), "frame": frame(position), "status": game.status,
            "cap": game.pending_cap, "outcome": game.outcome}
    if game.status == "playing":
        context = Context(black_rank=rank) if position.to_play == "B" else Context(white_rank=rank)
        row = apply_normalizer(encode(game, context, history=64), POLICY["normalizer"])
        data["input"] = {
            "rank": int(row["ranks"][0]), "ko": position.ko,
            "legal": row["legal"].tolist(), "scalars": row["scalars"].tolist(),
            "valid": row["scalar_valid"].astype(int).tolist(),
            "actions": row["history_actions"][-16:].tolist(),
            "colors": row["history_colors"][-16:].tolist(),
        }
    return data


app = FastAPI(openapi_url=None)
sessions: OrderedDict[str, tuple[Game, str]] = OrderedDict()
lock = Lock()


@app.middleware("http")
async def headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = (
        "private, max-age=31536000, immutable" if request.url.path.endswith(".bin")
        or request.url.path.startswith("/assets/") else "no-store")
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
        "object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.exception_handler(IllegalMove)
async def illegal_move(request, error):
    return Response(str(error), status_code=409)


@app.post("/api/open")
def open_game(record: Record):
    game = replay(record)
    session = token_urlsafe(24)
    with lock:
        sessions[session] = (game, record.rank)
        if len(sessions) > 32:
            sessions.popitem(last=False)
    return {"session": session, "previous": [frame(p) for p in game.positions[:-1]],
            **view(game, record.rank)}


def current(turn):
    if turn.session not in sessions:
        raise HTTPException(410, "Session expired")
    game, rank = sessions[turn.session]
    if turn.ply != len(game.moves):
        raise HTTPException(409, "Stale move")
    return game, rank


@app.post("/api/search")
def search(request: Search):
    """Prepare independent one-move positions. Only /move advances the game."""
    with lock:
        game, _ = current(request)
    if request.color == game.candidate_color or len(set(request.actions)) != len(request.actions):
        raise HTTPException(409, "Expected distinct computer moves")
    leaves, actions = [], []
    for action in request.actions:
        leaf = game.play(request.color, action)
        if leaf.status == "pending_adjudication":
            _, verdict = adjudicate(leaf)
            if verdict.white_minus_black_halfpoints is not None:
                leaves.append({"whiteLead": verdict.white_minus_black_halfpoints / 2})
                continue
            leaf, action = game, -1  # Evaluate the position before an unresolved second pass.
        leaves.append({"turn": leaf.position.to_play})
        actions.append(action)
    if actions:
        args = [len(game.moves), *(m.action for m in game.moves), *actions]
        result = subprocess.run([DIST.parent / "kenggo-features"], input=" ".join(map(str, args)).encode(),
                                stdout=subprocess.PIPE, check=True, timeout=5)
        rows = np.frombuffer(result.stdout, dtype=np.float32).reshape(len(actions), 361 * 22 + 19)
        for leaf, row in zip((item for item in leaves if "turn" in item), rows, strict=True):
            leaf.update(ones=np.flatnonzero(row[:-19]).tolist(), globals=row[-19:].tolist())
    return leaves


@app.post("/api/move")
def move(turn: Turn):
    with lock:
        game, rank = current(turn)
        if turn.action == "resign":
            if turn.color != game.candidate_color:
                raise HTTPException(409, "Only the human player can resign")
            game = game.resign(turn.color)
        else:
            game = finish(game.play(turn.color, turn.action))
        sessions[turn.session] = (game, rank)
        sessions.move_to_end(turn.session)
    return view(game, rank)


@app.post("/api/sgf")
def export(record: Record):
    metadata = {**record.model_dump(exclude={"moves", "resigned"}),
                "checkpoint": POLICY["checkpoint"], "weights": POLICY["sha256"],
                "normalizer": POLICY["normalizerHash"], "backend": "webgl2", "search": False}
    if record.style in ("search", "five", "eight"):
        metadata.update(search=record.style != "search" or record.rank != "12k",
                        recipe="e4-scratch-light-v1", lead_model=LEAD["model"], lead_weights=LEAD["sha256"])
    return Response(export_match_sgf(replay(record), metadata=metadata),
                    media_type="application/x-go-sgf")


app.mount("/", StaticFiles(directory=DIST, html=True))
