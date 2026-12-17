"""Actor registry. The DATABASE is the source of truth (actors + actor_channels tables), editable through the
API, so adding an actor needs no code change. Folders under capture/actors/ are only SEEDS that are loaded
into the database the first time (and hold the actor's reference photos):

    capture/actors/<actor-id>/profile.json          name, aliases, channels, queries, reference videos
    capture/actors/<actor-id>/references/images/    hand-picked high-quality face photos (jpg/png)
"""
import json
import re

from capture import config, db
from capture.face_verify import IMAGE_EXTS


def slugify(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def actor_dir(actor_id):
    return config.ACTORS_DIR / actor_id


def seed_profiles():
    """profile.json files on disk."""
    if not config.ACTORS_DIR.exists():
        return []
    out = []
    for d in sorted(config.ACTORS_DIR.iterdir()):
        if (d / "profile.json").exists():
            p = json.loads((d / "profile.json").read_text(encoding="utf-8"))
            p.setdefault("id", d.name)
            out.append(p)
    return out


def load_profile(conn, actor_id):
    """Profile as used by the pipeline: stored profile + current aliases + current channel registry."""
    a = db.get_actor(conn, actor_id)
    if not a:
        raise KeyError(f"unknown actor '{actor_id}'")
    p = dict(a["profile"] or {})
    p.update(id=a["id"], name=a["name"], aliases=a.get("aliases") or p.get("aliases") or [], active=bool(a.get("active", 1)))
    chans = db.list_channels(conn, actor_id)
    p["official_channels"] = [c for c in chans if c["kind"] == "official"]
    p["trusted_channels"] = [c for c in chans if c["kind"] == "trusted"]
    return p


def all_profiles(conn, active_only=True):
    return [load_profile(conn, a["id"]) for a in db.list_actors(conn, active_only)]


def create_actor(conn, name, aliases=None, **extra):
    profile = {"id": extra.pop("id", None) or slugify(name), "name": name, "aliases": aliases or [],
               "official_channels": [], "trusted_channels": [], "keywords": [], "reference_videos": [],
               "consent": {"simulated": True, "note": "Demo actor simulated as onboarded"}}
    profile.update({k: v for k, v in extra.items() if v is not None})
    (actor_dir(profile["id"]) / "references" / "images").mkdir(parents=True, exist_ok=True)
    db.upsert_actor(conn, profile, overwrite=True)
    return load_profile(conn, profile["id"])


def reference_images(actor_id):
    d = actor_dir(actor_id) / "references" / "images"
    return sorted(p for p in d.glob("*") if p.suffix.lower() in IMAGE_EXTS) if d.exists() else []


def sync_to_db(conn):
    """Load seed folders into the registry (never overwrites edits made through the API)."""
    for p in seed_profiles():
        db.upsert_actor(conn, p, overwrite=False)
        for kind in ("official", "trusted"):
            for ch in p.get(f"{kind}_channels", []) or []:
                ch = {"name": ch} if isinstance(ch, str) else ch
                db.add_channel(conn, p["id"], kind, ch.get("channel_id"), ch.get("handle"), ch.get("name"))
    return all_profiles(conn, active_only=False)
