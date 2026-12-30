"""Play only unstarted assignments from the frozen first check."""

import os

from kenggo.checkpoints import file_hash, json_hash
from tools import persona_refine as r

ORIGINAL = r.RUN / "check"
REST = r.RUN / "continuation"
STOP = r.RUN / "interruption"
SEALED = 9000
START = 9371
CHOICE = "1d995709d08ca81303e0e6077c876120aeee7cef701fcc5f2730f8ba8d98c31a"
FREEZE = "ed9858dbffae86baab133ac6eaf919977fb918f68e7f485962a781e7d3779ef4"
EVIDENCE = "adb10aabe6ba93925f403b84a81702dfbbde8c78f2f54d2a3abfe7c0316461fe"


def inputs(slots, choice):
    lock = r.freeze(choice, slots)
    lock["code"]["tools/persona_refit.py"] = file_hash(STOP / "persona_refit.py")
    if (json_hash(lock) != FREEZE or r.read(ORIGINAL / "freeze.json", FREEZE) != lock
            or file_hash(ORIGINAL / "slots.json") != lock["schedule"]
            or file_hash(r.RUN / "check.json") != CHOICE or file_hash(STOP / "inputs.json") != EVIDENCE):
        raise ValueError("Original decision or schedule changed")
    lock["code"].update({name: file_hash(name) for name in
                         ("tools/persona_resume.py", "plan/e3_persona_recovery_v2.md")})
    tail = slots[START:]
    return dict(lock, stage="continuation", schedule=json_hash(tail), size=len(tail),
                skipped_attempts=START, prefix=EVIDENCE, original=FREEZE)


def check_attempts(slots):
    started = {p.name for p in (ORIGINAL / "games").iterdir()}
    if started != {s["id"] for s in slots[:START]} or started.intersection(s["id"] for s in slots[START:]):
        raise ValueError("Unclear restart boundary")
    for s in slots[:START]:
        if not (ORIGINAL / "games" / s["id"] / "attempt.json").is_file():
            raise ValueError("Missing attempt record")
    hashes = r.read(STOP / "inputs.json", EVIDENCE)
    if any(file_hash(r.RUN / name) != digest for name, digest in hashes.items()):
        raise ValueError("Interrupted evidence changed")
    return hashes


def main():
    os.umask(0o077)
    if (r.runner.ACTIVE != r.runner.TEN or sorted(os.sched_getaffinity(0)) != list(r.runner.TEN.cpus)
            or not os.environ.get("INVOCATION_ID")):
        raise RuntimeError("Use the ten-core service")
    choice = r.read(r.RUN / "check.json", CHOICE)
    slots = r.schedule(choice)
    check_attempts(slots)
    if r.remaining(r.CUTOFF) < 4.5 * (len(slots) - START) + 120:
        raise TimeoutError("Insufficient time for the remaining matches")
    print("continuing", len(slots) - START, json_hash(inputs(slots, choice)), flush=True)
    r.runner.execute(REST, slots[START:], lambda: inputs(slots, choice))


if __name__ == "__main__":
    main()
