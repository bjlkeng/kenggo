"""Add names and observations to the private site without changing the model or saved keys."""

from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

from tools.persona_matches import BASE
from tools.persona_names import NAMES

SITE = Path("runs/e3-joint-demo-2026-12-24/review-fix/verified/site/index.html")
HTML = "c0c3efe937d9214112ff915ce1ff271ad180bb683debcec801318c861ba1f371"
OPENINGS = Path("runs/e3-persona-full-2026-12-23/20261129/later/openings.json")
OPENING_PIN = "daff5b0e44b19cfa74a7469261469e79227d230f20d58dacad41120e145c0d18"
HISTORY = Path("runs/e3-style-pilot-2026-12-23/signal.json")
HISTORY_PIN = "a2a9f3bdb4726219f4c6bba1e2589a6050366ae7e092e9680b531d4911bd2edd"
TRAITS = [
    (4, "Low moves", "Plays low along the edge more often, where territory is easier to enclose.",
     "Spends less of the opening on the lower lines than the peer average."),
    (5, "High moves", "Builds farther from the edge early, leaving room to expand toward the center.",
     "Ventures toward the center less often than peers in the opening."),
    (6, "Contact", "Plays against opposing stones more often, inviting close fighting.",
     "Makes fewer direct attachments and gives opposing groups more space."),
    (8, "Switches", "Switches to a distant part of the board more readily than peers.",
     "Makes fewer long switches, tending to stay nearer the last move."),
]


def pinned(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Changed input {path}")
    return raw


def opening(star, komoku):
    if star >= .8:
        return "Favors 4–4", "Strong preference for the 4–4 star point, a flexible base for outward influence."
    if komoku >= .8:
        return "Favors 3–4", "Strong preference for 3–4, taking a lower position that stakes out the corner."
    if star + komoku < .55:
        return "Other openings", "Often looks beyond the usual 4–4 and 3–4 points on the first turn."
    if abs(star - komoku) <= .18:
        return "Mixed opening", "Gives similar weight to the outward-facing 4–4 and the lower 3–4."
    if star > komoku:
        return "Leans toward 4–4", "Likes the 4–4 star point, leaving space in the corner to play for influence."
    return "Leans toward 3–4", "Gives the 3–4 point more weight, starting closer to the edge than at 4–4."


def cards(measurements=None):
    policy = json.loads(pinned(OPENINGS, OPENING_PIN))["output_correct40"]
    if measurements is None:
        data = np.array(json.loads(pinned(HISTORY, HISTORY_PIN))["rates"])
    else:
        if measurements.keys() != BASE.keys():
            raise ValueError("Missing player evidence")
        data = np.array([measurements[key]["rates"] for key in BASE])
    if data.shape != (120, 10) or not np.all((data >= 0) & (data <= 1)):
        raise ValueError("Invalid style measurements")
    result = {}
    for i, (key, name) in enumerate(NAMES.items()):
        group = data[10*(i//10):10*(i//10+1)]
        others = np.delete(group, i % 10, axis=0).mean(0)
        star, komoku = (policy[k][i] for k in ("star", "komoku"))
        tag, description = opening(star, komoku)
        traits, phrases = [], []
        for index, label, high, low in TRAITS:
            value, peer = data[i, index], others[index]
            traits.append(dict(label=label, value=round(100*value, 1), peer=round(100*peer, 1)))
            delta = value - peer
            phrases.append((abs(delta), high if delta > 0 else low))
        details = []
        for phase in (phrases[:2], phrases[2:]):
            distance, text = max(phase)
            if distance >= .02:
                details.append(text)
        if not details:
            details.append("Line height, contact and changes of direction are close to the average at this level.")
        card = dict(name=name, tag=tag, opening=description, star=round(star*100, 1),
                    komoku=round(komoku*100, 1), traits=traits, details=details)
        if measurements is not None:
            card.update({k: measurements[key][k] for k in ("games", "scores", "trial")})
        result[key] = card
    return result


def build_site(output, players):
    from tools.persona_site import build
    os.umask(0o077)
    original = pinned(SITE, HTML).split(b'<script type="application/json" id="assets">', 1)[1]
    data = json.loads(original.split(b"</script>", 1)[0])
    pack = data["profiles"]
    if not pack["joint"] or players.keys() != BASE.keys():
        raise ValueError("Expected the complete joint output pilot")
    for key, player in players.items():
        pack["ranks"][key[:-1]][key[-1]]["card"] = player
    output.mkdir()
    build(pack, output, joint_policy=data["policy"])
