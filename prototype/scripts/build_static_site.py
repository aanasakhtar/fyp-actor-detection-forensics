"""
Build the static GitHub Pages version of the prototype.

    python prototype/scripts/build_static_site.py --out _site

GitHub Pages can only serve files, so the published site cannot run SCRFD,
ArcFace or GenD. This script copies prototype/frontend/ and adds:

  config.js       turns on static mode (no analysis server on the same origin)
  demo-data.json  the fictional sample profiles and licence terms from db._seed,
                  the thresholds read from configs/*.yaml, the processing stage
                  list, and the model component descriptions, every one marked
                  "unavailable" because nothing can run on a static host.

No model output, video, face image or reference photo is written to the site.
Only numpy and pyyaml are needed (no torch / insightface), because the model
registry only describes components here and never loads them.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

STATIC_REASON = (
    "Not available on the static GitHub Pages site: models cannot run in the browser and no analysis "
    "server is connected. Run the prototype locally (prototype/README.md) or use \"Connect a local server\"."
)


def _relative(text: str) -> str:
    """Strip this machine's absolute repository path from descriptions."""
    return text.replace(str(REPO_ROOT) + os.sep, "").replace(str(REPO_ROOT), ".")


def build_demo_data() -> dict:
    tmp = tempfile.mkdtemp(prefix="fyp-static-")
    os.environ["FYP_DATA_DIR"] = tmp
    os.environ.setdefault("FYP_INGEST_ROOTS", str(Path(tmp) / "incoming"))
    sys.path.insert(0, str(REPO_ROOT))
    try:
        from prototype.backend import db, settings
        from prototype.backend.analysis import STAGES
        from prototype.backend.models import registry

        db.init_db(seed=True)
        actors = db.q("SELECT * FROM actors ORDER BY id")
        licences = db.q("SELECT * FROM licences ORDER BY id")

        components = {}
        for key, st in registry.status.items():
            d = st.as_dict()
            d.update(state="unavailable", reason=STATIC_REASON, details={}, loaded_at=None)
            d["model"] = _relative(d["model"])
            d["requirements"] = [_relative(r) for r in d["requirements"]]
            components[key] = d

        return {
            "generated_from": "prototype/backend (db._seed, settings, analysis.STAGES, models.registry)",
            "actors": actors,
            "licences": licences,
            "stages": [{"key": k, "label": lbl} for k, lbl in STAGES],
            "models": {
                "components": components,
                "thresholds": settings.THRESHOLDS,
                "threshold_sources": settings.THRESHOLD_SOURCES,
                "gend_backbone": settings.GEND_BACKBONE,
                "ingest_roots": ["prototype/data/incoming"],
            },
        }
    finally:
        try:
            from prototype.backend import db as _db
            c = getattr(_db._local, "conn", None)
            if c is not None:
                c.close()
        except Exception:
            pass
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="_site", help="output folder (default: _site)")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(REPO_ROOT / "prototype" / "frontend", out)

    data = build_demo_data()
    (out / "demo-data.json").write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")
    (out / "config.js").write_text(
        "/* Written by prototype/scripts/build_static_site.py for the GitHub Pages build. */\n"
        "window.FYP_CONFIG = { staticSite: true };\n",
        encoding="utf-8",
    )
    (out / ".nojekyll").write_text("", encoding="utf-8")
    print(f"Static site written to {out}")
    print(f"  {len(data['actors'])} sample actors, {len(data['licences'])} licence records, "
          f"{len(data['models']['components'])} model components (all unavailable)")


if __name__ == "__main__":
    main()
