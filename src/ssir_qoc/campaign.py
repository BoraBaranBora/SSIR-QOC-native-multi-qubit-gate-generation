"""Canonical December 11 eight-target NV campaign. Historical campaigns are not defaults."""
import json
from pathlib import Path
from .models.nv.publication import GATES

CAMPAIGNS = {g: {"config": "publication.json", "duration_us": 10.0, "bins": 361} for g in GATES}
REPRESENTATIVES = {"ZZZI": (323,335,426), "ZZIZ": (342,), "ZIZZ": (430,), "ZZZZ": (35,), "XZZI": (366,), "XZIZ": (53,), "XIZZ": (77,), "XZZZ": (199,)}

def campaign_config(repo, gate, override=None):
    entry = CAMPAIGNS[gate]
    path = (Path(override) if override else Path(repo)/"configs"/entry["config"]).resolve()
    return path, json.loads(path.read_text(encoding="utf-8-sig"))

def run_dir(repo, gate, seed):
    return Path(repo)/"results/publication/controls"/gate.lower()/f"seed_{seed:04d}"/GATES[gate]
