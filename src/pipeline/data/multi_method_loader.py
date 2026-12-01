"""
Multi-method dataset discovery, deterministic stratified sampling, and leakage-free
Train/Test partitioning for large-scale benchmarks (Celeb-DF++ and DF40).

Supports:
  - Video files (.mp4, .avi, .mov, .mkv, .webm)
  - Pre-extracted video frame folders (e.g. DF40 DeepfakeBench <method>/<domain>/<vid>/000.png)
  - Single-image synthesis folders (e.g. DF40 EFS/FE <method>/*.png)
"""

import os
import re
import glob
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Set
import numpy as np

from .metadata import parse_celebdf_filename, parse_ffpp_filename
from ..utils.logging import get_logger

logger = get_logger("multi_method_loader")

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

# Directories that contain metadata/splits rather than media
IGNORED_DIR_NAMES = {
    "splits", "protocols", "dataset_json", "preprocessing", "data_structure",
    "meta", "metadata", "annotations", "lists", "__pycache__", ".git"
}

# Structural wrapper folders that are NOT method names (when used as outer/inner containers)
WRAPPER_DIR_NAMES = {
    "videos", "video", "frames", "frame", "images", "image", "img", "imgs",
    "raw", "c23", "c40", "rgb", "train", "val", "valid", "validation", "test",
    "testing", "training", "dataset", "datasets", "data", "synthesis",
    "manipulated_sequences", "original_sequences", "fake", "fakes", "forged",
    "cdf", "ff", "ffpp", "celeb-df-pp", "celeb-df-v3", "celebdf_pp",
    "celebdf++", "celeb-df++", "df40"
}

# Canonical real folder markers (lowercase normalized)
REAL_FOLDER_MARKERS = {
    "real", "reals", "real_videos", "celeb-real", "celebreal", "youtube-real",
    "youtubereal", "original", "originals", "ff_real", "ff-real", "cdf_real",
    "cdf-real", "actors", "youtube", "authentic"
}

# Super-category folder prefixes/names
SUPER_CATEGORY_MAP = {
    "fs": "FS",
    "faceswap": "FS",
    "face-swap": "FS",
    "face_swap": "FS",
    "face-swapping": "FS",
    "face_swapping": "FS",
    "fr": "FR",
    "facereenact": "FR",
    "face-reenact": "FR",
    "face-reenactment": "FR",
    "face_reenactment": "FR",
    "tf": "TF",
    "talkingface": "TF",
    "talking-face": "TF",
    "talking_face": "TF",
    "talking-head": "TF",
    "talking_head": "TF",
    "efs": "EFS",
    "entire-face-synthesis": "EFS",
    "entire_face_synthesis": "EFS",
    "aigc": "EFS",
    "fe": "FE",
    "face-editing": "FE",
    "face_editing": "FE",
}

# Known methods -> canonical super-category when flat under root
KNOWN_METHOD_TO_SUPERCATEGORY = {
    # FS (Face-Swap)
    "faceswap": "FS", "fsgan": "FS", "deepfacelab": "FS", "dfl": "FS",
    "simswap": "FS", "infoswap": "FS", "facedancer": "FS", "mobileswap": "FS", "mobilefaceswap": "FS",
    "inswap": "FS", "inswapper": "FS", "uniface": "FS", "blendface": "FS",
    "e4s": "FS", "megafs": "FS", "hififace": "FS", "faceshifter": "FS",
    "roop": "FS", "facefusion": "FS", "ghost": "FS", "deepfakes": "FS",
    "celeb-synthesis": "FS", "celebsynthesis": "FS",
    # FR (Face-Reenactment)
    "face2face": "FR", "neuraltextures": "FR", "fomm": "FR", "facevid2vid": "FR",
    "fsnet": "FR", "fsrt": "FR", "heygen": "FR", "lia": "FR", "tpsmm": "FR", "mcnet": "FR",
    "mraa": "FR", "dagan": "FR", "da_gan": "FR", "hyperreenact": "FR",
    "pirender": "FR", "liveportrait": "FR", "one_shot_free_view": "FR",
    "facer2v": "FR", "vid2vid": "FR", "x2face": "FR", "icface": "FR",
    # TF (Talking-Face)
    "wav2lip": "TF", "sadtalker": "TF", "ip-lap": "TF", "iplap": "TF", "ip_lap": "TF",
    "anitalker": "TF", "edtalk": "TF", "float": "TF", "real3d-portrait": "TF",
    "real3dportrait": "TF", "echomimic": "TF", "hallo": "TF",
    "musetalk": "TF", "dinet": "TF", "talklip": "TF", "video-retalking": "TF",
    "videoretalking": "TF", "geneface": "TF", "ernerf": "TF", "makelttalk": "TF",
    "pc-avs": "TF", "pcavs": "TF", "audio2head": "TF", "moditalk": "TF",
    # EFS (Entire Face Synthesis)
    "stylegan": "EFS", "stylegan2": "EFS", "stylegan3": "EFS", "styleganxl": "EFS",
    "midjourney": "EFS", "midjourney-v6": "EFS", "dit": "EFS", "sit": "EFS",
    "pixart": "EFS", "pixart-alpha": "EFS", "vqgan": "EFS", "ddpm": "EFS",
    "ddim": "EFS", "adm": "EFS", "ldm": "EFS", "sd1.5": "EFS", "sd15": "EFS",
    "sd2.1": "EFS", "sd21": "EFS", "sdxl": "EFS", "flux": "EFS",
    "whichisreal": "EFS", "progan": "EFS",
    # FE (Face Editing)
    "stargan": "FE", "stargan2": "FE", "styleclip": "FE", "e4e": "FE",
    "collaborative-diffusion": "FE", "collaborative_diffusion": "FE",
    "colldiff": "FE", "psp": "FE", "interfacegan": "FE", "fse": "FE",
}

# Default method names representing Celeb-DF v2 face-swaps to skip in Celeb-DF++
DEFAULT_CELEBDF_PP_SKIP_METHODS = {
    "celeb-synthesis", "celebsynthesis", "celeb-df", "celebdf",
    "celeb-df-v2", "celebdfv2", "celebdf_v2", "cdfv2", "cdf-v2",
    "cdf_v2", "celeb-df-v1", "legacy-celeb-df"
}

FRAME_NAME_RE = re.compile(r"^(?:frame_?|img_?|f_?)?\d{1,7}$", re.IGNORECASE)


def _norm_token(s: str) -> str:
    return s.strip().lower().replace(" ", "-")


def _norm_compact(s: str) -> str:
    return re.sub(r"[-_\s]+", "", s.strip().lower())


@dataclass
class MultiMethodSample:
    """Unified metadata container for a video, frame sequence, or image sample."""
    sample_id: str
    media_type: str                 # 'video', 'frames', or 'image'
    path: str                       # Video file, directory of frames, or single image path
    is_fake: bool
    method: str                     # Generator method (or real subset e.g. 'Celeb-real')
    super_category: str             # 'Real', 'FS', 'FR', 'TF', 'EFS', 'FE', or 'Fake'
    source_domain: Optional[str] = None
    target_id: Optional[str] = None
    has_shared_identity: bool = False
    frame_paths: List[str] = field(default_factory=list)


def _infer_target_id(name_stem: str, method: str, is_fake: bool) -> Tuple[str, bool]:
    """
    Extract celebrity/source identity ID if filename follows Celeb-DF or FF++ conventions.
    Returns (target_id, has_shared_identity).
    """
    # Celeb-DF format: id0_0000 or id0_id16_0000
    m_celeb = re.match(r"^(id\d+)_", name_stem, re.IGNORECASE)
    if m_celeb:
        return m_celeb.group(1).lower(), True

    # FF++ format: 003.mp4 or 003_045.mp4
    if re.match(r"^\d{3}(?:_\d{3})?$", name_stem):
        tid, _ = parse_ffpp_filename(name_stem)
        return f"ff_{tid}", True

    if "celeb" in method.lower() and not is_fake:
        tid, _ = parse_celebdf_filename(name_stem, method)
        if tid.lower().startswith("id"):
            return tid.lower(), True

    # Fallback: unique sample identifier (stratified per-method during splits)
    return f"{method}::{name_stem}", False


def _parse_hierarchy(
    rel_parts: List[str],
    is_leaf_dir_frames: bool = False
) -> Tuple[str, str, bool, Optional[str]]:
    """
    Parse relative path parts (excluding the file or leaf video-frame folder name)
    into (super_category, method, is_fake, source_domain).
    """
    # Extract source domain if present (e.g. 'cdf', 'ff')
    source_domain = None
    cleaned_parts: List[str] = []
    explicit_real = False
    explicit_super: Optional[str] = None

    for i, part in enumerate(rel_parts):
        tok = _norm_token(part)
        tok_compact = _norm_compact(part)

        # Strip optional parenthetical suffix like "Face-swap (FS)"
        tok_base = re.sub(r"\s*\([^)]*\)\s*", "", tok).strip()

        if tok in {"cdf", "celebdf", "celeb-df", "celeb-df-v2"}:
            source_domain = "cdf"
        elif tok in {"ff", "ffpp", "faceforensics", "faceforensics++"}:
            source_domain = "ff"

        if tok in REAL_FOLDER_MARKERS or tok_compact in {"celebreal", "youtubereal", "ffreal", "cdfreal"}:
            explicit_real = True

        # Check super-category markers (only treat as wrapper if deeper method folders exist)
        mapped_sc = SUPER_CATEGORY_MAP.get(tok) or SUPER_CATEGORY_MAP.get(tok_base)
        if mapped_sc is not None:
            explicit_super = mapped_sc
            # Keep it in cleaned_parts only if it is the deepest meaningful directory
            if i == len(rel_parts) - 1:
                cleaned_parts.append(part)
            continue

        if tok in WRAPPER_DIR_NAMES:
            # Keep real markers even if inside wrapper list
            if tok in REAL_FOLDER_MARKERS:
                cleaned_parts.append(part)
            continue

        cleaned_parts.append(part)

    # Determine method name
    if cleaned_parts:
        method = cleaned_parts[-1]
    elif rel_parts:
        # Everything was wrappers/super-categories; pick deepest non-generic dir
        non_generic = [p for p in rel_parts if _norm_token(p) not in {"frames", "videos", "images", "c23", "c40", "raw", "cdf", "ff"}]
        method = non_generic[-1] if non_generic else rel_parts[-1]
    else:
        method = "Real" if explicit_real else "Unknown"

    is_fake = not explicit_real
    if not is_fake:
        super_category = "Real"
    elif explicit_super is not None:
        super_category = explicit_super
    else:
        m_norm = _norm_token(method)
        m_comp = _norm_compact(method)
        super_category = (
            KNOWN_METHOD_TO_SUPERCATEGORY.get(m_norm)
            or KNOWN_METHOD_TO_SUPERCATEGORY.get(m_comp)
            or "Fake"
        )

    return super_category, method, is_fake, source_domain


class MultiMethodDatasetLoader:
    """
    Discovers and manages multi-generator deepfake benchmarks (Celeb-DF++, DF40, etc.).
    Handles raw videos, DeepfakeBench frame directories, and single-image AIGC folders.
    """

    def __init__(
        self,
        data_root: str,
        dataset_type: str = "auto",
        real_dirs: Optional[List[str]] = None,
        skip_methods: Optional[List[str]] = None,
    ):
        self.data_root = data_root
        self.dataset_type = dataset_type.lower().strip()
        self.real_dirs = real_dirs or []
        self.skip_methods_norm: Set[str] = set()

        if self.dataset_type in {"celebdf_pp", "celebdf++", "celeb-df++", "celeb-df-pp"}:
            self.skip_methods_norm.update(DEFAULT_CELEBDF_PP_SKIP_METHODS)

        if skip_methods:
            for sm in skip_methods:
                self.skip_methods_norm.add(_norm_token(sm))
                self.skip_methods_norm.add(_norm_compact(sm))

        self.samples: List[MultiMethodSample] = []
        self.skipped_counts: Dict[str, int] = {}
        self._seen_sample_ids: Set[str] = set()
        self._scan_all()

    def _build_sample_id(self, method: str, stem: str, src_dom: Optional[str], rel_dir: str) -> str:
        base = f"{method}/{src_dom}/{stem}" if src_dom else f"{method}/{stem}"
        if base not in self._seen_sample_ids:
            self._seen_sample_ids.add(base)
            return base
        # Disambiguate using relative directory (e.g. c23 vs c40 or nested subfolders)
        clean_rel = rel_dir.replace("\\", "/").strip("/")
        unique = f"{clean_rel}/{stem}" if clean_rel else base
        idx = 1
        cand = unique
        while cand in self._seen_sample_ids:
            cand = f"{unique}#{idx}"
            idx += 1
        self._seen_sample_ids.add(cand)
        return cand

    def _should_skip_method(self, method: str, is_fake: bool) -> bool:
        if not is_fake or not self.skip_methods_norm:
            return False
        m_tok = _norm_token(method)
        m_comp = _norm_compact(method)
        return (
            m_tok in self.skip_methods_norm
            or m_comp in self.skip_methods_norm
            or any(s == m_tok or s == m_comp for s in self.skip_methods_norm)
        )

    def _scan_directory(self, root_dir: str, only_real: bool = False) -> None:
        if not root_dir or not os.path.exists(root_dir):
            logger.warning(f"Dataset directory does not exist: {root_dir}")
            return

        root_abs = os.path.abspath(root_dir)
        # Track leaf directories containing images (to distinguish frame folders vs flat image folders)
        dir_images: Dict[str, List[str]] = {}
        dir_has_videos: Set[str] = set()

        for cur_root, dirs, files in os.walk(root_abs):
            # Prune non-media metadata directories
            dirs[:] = sorted([d for d in dirs if _norm_token(d) not in IGNORED_DIR_NAMES and not d.startswith(".")])

            vid_files = sorted([f for f in files if os.path.splitext(f)[1].lower() in VIDEO_EXTS])
            img_files = sorted([f for f in files if os.path.splitext(f)[1].lower() in IMAGE_EXTS])

            if vid_files:
                dir_has_videos.add(cur_root)
                rel_dir = os.path.relpath(cur_root, root_abs)
                rel_parts = [] if rel_dir == "." else rel_dir.split(os.sep)
                super_cat, method, is_fake, src_dom = _parse_hierarchy(rel_parts)

                if only_real and is_fake:
                    continue
                if self._should_skip_method(method, is_fake):
                    self.skipped_counts[method] = self.skipped_counts.get(method, 0) + len(vid_files)
                    continue

                for vf in vid_files:
                    v_path = os.path.join(cur_root, vf)
                    stem = os.path.splitext(vf)[0]
                    tid, shared_id = _infer_target_id(stem, method, is_fake)
                    sid = self._build_sample_id(method, stem, src_dom, rel_dir)
                    self.samples.append(MultiMethodSample(
                        sample_id=sid,
                        media_type="video",
                        path=v_path,
                        is_fake=is_fake,
                        method=method,
                        super_category=super_cat,
                        source_domain=src_dom,
                        target_id=tid,
                        has_shared_identity=shared_id,
                    ))
            elif img_files:
                dir_images[cur_root] = [os.path.join(cur_root, im) for im in img_files]

        # Resolve image directories (if not already video dirs)
        for img_dir, img_paths in sorted(dir_images.items()):
            if img_dir in dir_has_videos:
                continue

            rel_dir = os.path.relpath(img_dir, root_abs)
            rel_parts = [] if rel_dir == "." else rel_dir.split(os.sep)
            if not rel_parts:
                continue

            parent_dir = os.path.dirname(img_dir)
            sibling_img_dirs = sum(1 for d in dir_images if os.path.dirname(d) == parent_dir)
            stems = [os.path.splitext(os.path.basename(p))[0] for p in img_paths]
            looks_like_frame_seq = all(FRAME_NAME_RE.match(s) for s in stems[:min(10, len(stems))])

            # Check super-category if we treat parent vs cur_root
            sc_cur, meth_cur, fake_cur, dom_cur = _parse_hierarchy(rel_parts)
            sc_par, meth_par, fake_par, dom_par = _parse_hierarchy(rel_parts[:-1]) if len(rel_parts) >= 2 else (sc_cur, meth_cur, fake_cur, dom_cur)

            # Frame sequence folder heuristic: e.g. <method>/<domain>/frames/<vid_id>/000.png
            is_frame_folder = (
                sc_par not in {"EFS", "FE"}
                and sc_cur not in {"EFS", "FE"}
                and len(rel_parts) >= 2
                and sibling_img_dirs >= 2
                and looks_like_frame_seq
            )

            if is_frame_folder:
                super_cat, method, is_fake, src_dom = sc_par, meth_par, fake_par, dom_par
                if only_real and is_fake:
                    continue
                if self._should_skip_method(method, is_fake):
                    self.skipped_counts[method] = self.skipped_counts.get(method, 0) + 1
                    continue

                vid_folder_name = rel_parts[-1]
                tid, shared_id = _infer_target_id(vid_folder_name, method, is_fake)
                sid = self._build_sample_id(method, vid_folder_name, src_dom, "/".join(rel_parts[:-1]))
                self.samples.append(MultiMethodSample(
                    sample_id=sid,
                    media_type="frames",
                    path=img_dir,
                    is_fake=is_fake,
                    method=method,
                    super_category=super_cat,
                    source_domain=src_dom,
                    target_id=tid,
                    has_shared_identity=shared_id,
                    frame_paths=img_paths,
                ))
            else:
                # Independent image samples (e.g. EFS/FE AIGC images or flat crops)
                super_cat, method, is_fake, src_dom = sc_cur, meth_cur, fake_cur, dom_cur
                if only_real and is_fake:
                    continue
                if self._should_skip_method(method, is_fake):
                    self.skipped_counts[method] = self.skipped_counts.get(method, 0) + len(img_paths)
                    continue

                for ip in img_paths:
                    stem = os.path.splitext(os.path.basename(ip))[0]
                    tid, shared_id = _infer_target_id(stem, method, is_fake)
                    sid = self._build_sample_id(method, stem, src_dom, rel_dir)
                    self.samples.append(MultiMethodSample(
                        sample_id=sid,
                        media_type="image",
                        path=ip,
                        is_fake=is_fake,
                        method=method,
                        super_category=super_cat,
                        source_domain=src_dom,
                        target_id=tid,
                        has_shared_identity=shared_id,
                        frame_paths=[ip],
                    ))

    def _scan_all(self) -> None:
        self._scan_directory(self.data_root, only_real=False)
        for rdir in self.real_dirs:
            self._scan_directory(rdir, only_real=True)

        n_real = sum(1 for s in self.samples if not s.is_fake)
        n_fake = sum(1 for s in self.samples if s.is_fake)
        n_methods = len({s.method for s in self.samples if s.is_fake})
        logger.info(
            f"Scanned {len(self.samples)} samples ({n_real} Real, {n_fake} Fake across {n_methods} methods). "
            f"Skipped legacy methods: {self.skipped_counts}"
        )

    def get_method_counts(self) -> Dict[str, Dict[str, int]]:
        """Return inventory summary grouped by method."""
        inv: Dict[str, Dict[str, int]] = {}
        for s in self.samples:
            key = s.method
            if key not in inv:
                inv[key] = {"count": 0, "is_fake": int(s.is_fake), "super_category": s.super_category}
            inv[key]["count"] += 1
        return inv

    def sample_dataset(
        self,
        fakes_per_method: int = 300,
        max_reals: int = 0,
        sample_by: str = "method",
        seed: int = 42,
    ) -> List[MultiMethodSample]:
        """
        Deterministically sample fakes while preserving Real videos in the pipeline.

        Args:
            fakes_per_method: Number of fake samples to draw per method (or per super_category
                              when sample_by='super_category'). 0 = keep all.
            max_reals: Maximum total real samples to keep. 0 = keep ALL real samples (default).
            sample_by: 'method' (default) or 'super_category'.
            seed: Random seed for reproducible sampling.
        """
        rng = np.random.RandomState(seed)

        reals = [s for s in self.samples if not s.is_fake]
        if max_reals > 0 and len(reals) > max_reals:
            # Stratified cap across real subsets if multiple exist (e.g. Celeb-real + YouTube-real)
            by_real_method: Dict[str, List[MultiMethodSample]] = {}
            for r in reals:
                by_real_method.setdefault(r.method, []).append(r)
            selected_reals: List[MultiMethodSample] = []
            total_r = len(reals)
            for rm, items in sorted(by_real_method.items()):
                items_sorted = sorted(items, key=lambda x: x.path)
                quota = max(1, int(round(max_reals * (len(items_sorted) / total_r))))
                if len(items_sorted) > quota:
                    idx = rng.choice(len(items_sorted), size=quota, replace=False)
                    selected_reals.extend([items_sorted[i] for i in sorted(idx)])
                else:
                    selected_reals.extend(items_sorted)
            reals = selected_reals[:max_reals]

        fakes = [s for s in self.samples if s.is_fake]
        selected_fakes: List[MultiMethodSample] = []

        if fakes_per_method <= 0:
            selected_fakes = fakes
        elif sample_by == "super_category":
            # Stratified across methods inside each super_category
            by_sc: Dict[str, Dict[str, List[MultiMethodSample]]] = {}
            for f in fakes:
                by_sc.setdefault(f.super_category, {}).setdefault(f.method, []).append(f)
            for sc, meth_map in sorted(by_sc.items()):
                methods = sorted(meth_map.keys())
                total_sc = sum(len(meth_map[m]) for m in methods)
                if total_sc <= fakes_per_method:
                    for m in methods:
                        selected_fakes.extend(meth_map[m])
                else:
                    per_m = max(1, fakes_per_method // len(methods))
                    rem = fakes_per_method
                    pool_leftovers: List[MultiMethodSample] = []
                    for m in methods:
                        items = sorted(meth_map[m], key=lambda x: x.path)
                        take = min(len(items), per_m, rem)
                        idx = set(rng.choice(len(items), size=take, replace=False).tolist()) if take > 0 else set()
                        selected_fakes.extend([items[i] for i in sorted(idx)])
                        pool_leftovers.extend([items[i] for i in range(len(items)) if i not in idx])
                        rem -= take
                    if rem > 0 and pool_leftovers:
                        extra_idx = rng.choice(len(pool_leftovers), size=min(rem, len(pool_leftovers)), replace=False)
                        selected_fakes.extend([pool_leftovers[i] for i in sorted(extra_idx)])
        else:
            # Sample N fakes per method
            by_method: Dict[str, List[MultiMethodSample]] = {}
            for f in fakes:
                by_method.setdefault(f.method, []).append(f)
            for m, items in sorted(by_method.items()):
                items_sorted = sorted(items, key=lambda x: x.path)
                if len(items_sorted) <= fakes_per_method:
                    selected_fakes.extend(items_sorted)
                else:
                    idx = rng.choice(len(items_sorted), size=fakes_per_method, replace=False)
                    selected_fakes.extend([items_sorted[i] for i in sorted(idx)])

        combined = reals + selected_fakes
        logger.info(
            f"Sampled dataset ({sample_by}={fakes_per_method}): "
            f"{len(reals)} Real + {len(selected_fakes)} Fake = {len(combined)} total samples."
        )
        return combined

    @staticmethod
    def get_train_test_splits(
        samples: List[MultiMethodSample],
        train_ratio: float = 0.70,
        seed: int = 42,
    ) -> Tuple[List[MultiMethodSample], List[MultiMethodSample]]:
        """
        Partition samples into Calibration/Train and Held-Out Test splits:
          - Samples with shared celebrity/subject target IDs (e.g. Celeb-DF id0..id61, FF++ 000..999)
            are split strictly by target_id (zero identity leakage).
          - Standalone samples without shared IDs (e.g. YouTube-real, DF40 EFS/FE images)
            are split via deterministic per-method stratification so every method appears in both splits.
        """
        rng = np.random.RandomState(seed)

        shared_samples = [s for s in samples if s.has_shared_identity]
        standalone_samples = [s for s in samples if not s.has_shared_identity]

        train_out: List[MultiMethodSample] = []
        test_out: List[MultiMethodSample] = []

        # 1. Identity-disjoint partition for shared-ID samples
        if shared_samples:
            shared_ids = sorted({s.target_id for s in shared_samples if s.target_id is not None})
            rng.shuffle(shared_ids)
            n_tr_ids = max(1, int(round(len(shared_ids) * train_ratio)))
            if len(shared_ids) > 1 and n_tr_ids >= len(shared_ids):
                n_tr_ids = len(shared_ids) - 1
            tr_id_set = set(shared_ids[:n_tr_ids])
            for s in shared_samples:
                if s.target_id in tr_id_set:
                    train_out.append(s)
                else:
                    test_out.append(s)

        # 2. Per-method stratified partition for standalone samples
        if standalone_samples:
            by_method: Dict[str, List[MultiMethodSample]] = {}
            for s in standalone_samples:
                by_method.setdefault(s.method, []).append(s)
            for m, items in sorted(by_method.items()):
                items_sorted = sorted(items, key=lambda x: x.path)
                perm = rng.permutation(len(items_sorted))
                n_tr = max(1, int(round(len(items_sorted) * train_ratio))) if len(items_sorted) > 1 else 1
                if len(items_sorted) > 1 and n_tr >= len(items_sorted):
                    n_tr = len(items_sorted) - 1
                tr_idx = set(perm[:n_tr].tolist())
                for i, item in enumerate(items_sorted):
                    if i in tr_idx:
                        train_out.append(item)
                    else:
                        test_out.append(item)

        return train_out, test_out
