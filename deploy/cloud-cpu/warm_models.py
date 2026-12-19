"""
Build-time check for the CPU cloud image: download every model the image is meant to run
and fail the build if any of them does not load. Skyra-RL is not loaded (GPU only).

Run from the repository root:  PYTHONPATH=.:src python deploy/cloud-cpu/warm_models.py
"""

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

# Keep the build's scratch database out of the image's data directory.
import os  # noqa: E402

os.environ["FYP_DATA_DIR"] = tempfile.mkdtemp(prefix="warm-")

from prototype.backend import settings  # noqa: E402
from prototype.backend.models import registry  # noqa: E402

keys = ["scrfd", "arcface", "gend"]
if settings.TEMPORAL_HEAD_PATH.exists():
    keys.append("temporal_head")
else:
    print(f"note: {settings.TEMPORAL_HEAD_PATH} is not in the build context; P3 will show as unavailable.")

failed = []
for key in keys:
    st = registry.ensure(key)
    print(f"{key}: {st.state}" + (f" ({st.reason})" if st.reason else ""))
    if st.state != "available":
        failed.append(key)

print(json.dumps({k: registry.status[k].details.get("weights_check") for k in ["gend"]}, indent=1))
if failed:
    sys.exit(f"Models that did not load: {', '.join(failed)}")
