"""Prepare per-accession risk and business passages, plus optional risk embeddings."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from .parse import blocks, section
from .semantic import Encoder, REVISION


def read_sections(root, accession):
    return json.loads((root / "sections" / (accession + ".json")).read_text())


def prepare_one(path, cache, encoder=None):
    acc = path.name.split(".")[0]
    dest = cache / "sections" / (acc + ".json")
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists():
        lines = blocks(gzip.decompress(path.read_bytes()))
        doc = {scope: section(lines, scope) for scope in ("risk", "business")}
        dest.write_text(json.dumps(doc, ensure_ascii=False))
    doc = json.loads(dest.read_text())
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()[:16]
    vfile = cache / ("vectors-" + REVISION[:8]) / f"{acc}-{digest}.npy"
    if encoder and doc["risk"] and not vfile.exists():
        vfile.parent.mkdir(exist_ok=True)
        vectors = encoder(doc["risk"])
        np.save(vfile, vectors)
    return doc, vfile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--semantic", action="store_true")
    args = p.parse_args()
    encoder = Encoder(args.cache) if args.semantic else None
    for path in sorted((args.cache / "html").glob("*.html.gz")):
        doc, _ = prepare_one(path, args.cache, encoder)
        print(path.name, len(doc["risk"]), flush=True)


if __name__ == "__main__":
    main()
