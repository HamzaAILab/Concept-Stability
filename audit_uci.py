"""Standalone UCI audit. Avoids expensive stability or powerset enumeration."""

import json, hashlib
from pathlib import Path
from src.dataset import load
from src.model import concepts

path = Path("data/mushroom.data")
c = load(path)
lattice = concepts(c)
record = dict(
    source="https://archive.ics.uci.edu/static/public/73/mushroom.zip",
    file="agaricus-lepiota.data",
    raw_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    shape=c.incidence.shape,
    attributes=c.attributes,
    context_sha256=c.digest,
    concepts=len(lattice),
    nonempty=sum(bool(a) for a in lattice.values()),
    max_nonempty=max(b.bit_count() for b, a in lattice.items() if a),
)
Path("data/uci_audit.json").write_text(json.dumps(record, indent=2))
print(record["shape"], record["concepts"])
