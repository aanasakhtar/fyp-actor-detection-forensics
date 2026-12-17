"""
Real-model smoke test for the prototype pipeline.

Skipped unless FYP_RUN_MODEL_SMOKE=1, because it downloads the InsightFace
buffalo_l pack (~280 MB, GitHub) and, with FYP_SMOKE_GEND=1, the GenD CLIP
checkpoint and backbone (~3 GB, Hugging Face).

It checks that the models load and that a real video produces findings. It
does not measure accuracy: the reference photos are frames from the same clip.

    FYP_RUN_MODEL_SMOKE=1 PYTHONPATH=. python -m pytest prototype/tests/test_model_smoke.py -q
    FYP_RUN_MODEL_SMOKE=1 FYP_SMOKE_GEND=1 PYTHONPATH=. python -m pytest prototype/tests/test_model_smoke.py -q
"""

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
VIDEO = ROOT / "video_storage" / "instagram_DgGRyMNRWUg.mp4"

pytestmark = pytest.mark.skipif(os.environ.get("FYP_RUN_MODEL_SMOKE") != "1",
                                reason="model smoke test is opt-in (set FYP_RUN_MODEL_SMOKE=1)")


@pytest.fixture()
def modules(tmp_path, monkeypatch):
    monkeypatch.setenv("FYP_DATA_DIR", str(tmp_path / "data"))
    if os.environ.get("FYP_SMOKE_GEND") != "1":
        monkeypatch.setenv("FYP_DISABLE_GEND", "1")
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "src"))
    for m in [m for m in sys.modules if m.startswith("prototype")]:
        del sys.modules[m]
    from prototype.backend import analysis, models, settings
    settings.ensure_dirs()
    return analysis, models


def test_models_load_and_video_is_analysed(modules, tmp_path):
    import cv2
    analysis, models = modules
    assert VIDEO.exists(), f"sample video missing: {VIDEO}"

    for key in ("scrfd", "arcface"):
        st = models.registry.ensure(key)
        assert st.state == "available", f"{key}: {st.reason}"

    # Reference photo: the clearest face frame in the clip's first second.
    cap = cv2.VideoCapture(str(VIDEO))
    ok, frame = cap.read()
    cap.release()
    assert ok
    ref = tmp_path / "ref.jpg"
    cv2.imwrite(str(ref), frame)
    emb = analysis.embed_reference(ref)
    assert emb["status"] == "enrolled", emb
    assert len(emb["embedding"]) == 512

    stages = {}
    res = analysis.analyse_video(VIDEO, [{"id": 1, "name": "smoke", "embeddings": [emb["embedding"]]}], 1,
                                 lambda s, k, p: stages.update({k: s[k]["state"]}))
    assert res["faces_detected"] > 0 and res["tracks"]
    best = max(t["identity"]["similarity"] for t in res["tracks"])
    assert best >= analysis.settings.THRESHOLDS["identity_match"]   # same clip, so at least one track should match
    for t in res["tracks"]:
        assert 0.0 <= t["face_detection"]["mean_confidence"] <= 1.0
        assert t["evidence"]

    if os.environ.get("FYP_SMOKE_GEND") == "1":
        gend = models.registry.status["gend"]
        assert gend.state == "available", gend.reason
        assert gend.details["weights_check"]["missing_from_checkpoint"] == 0
        scored = [t for t in res["tracks"] if t["alteration"]["score"] is not None]
        assert scored and all(0.0 <= t["alteration"]["score"] <= 1.0 for t in scored)
    else:
        # GenD disabled: the stage must be reported unavailable, with no score shown.
        assert stages.get("alteration") in ("unavailable", "skipped")
        assert all(t["alteration"]["score"] is None for t in res["tracks"])
