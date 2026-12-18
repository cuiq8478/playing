import json
from dataclasses import asdict
from importlib.resources import files
from pathlib import Path

from piano_rl.keyboard import KEYS


def write_replay(directory, frames, env, label):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    data = {
        "label": label, "frames": frames, "events": env.tracker.events,
        "metrics": env.tracker.metrics(), "notes": [asdict(note) for note in env.score.notes],
        "keys": [{"pitch": key.pitch, "x": key.x, "black": key.black,
                  "width": key.width, "height": key.height, "travel": key.travel} for key in KEYS],
    }
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False)
    (directory / "episode.json").write_text(payload, encoding="utf-8")
    template = files("piano_rl").joinpath("replay.html").read_text(encoding="utf-8")
    (directory / "replay.html").write_text(template.replace("__REPLAY_DATA__", payload.replace("<", "\\u003c")), encoding="utf-8")
