"""
Skyra (arXiv:2512.15693v2) MLLM Video Detector for Grounded Artifact Reasoning.

Supports JoeLeelyf/Skyra-RL and JoeLeelyf/Skyra-SFT (Qwen2.5-VL-7B backbone)
using official 16-frame 256p INTER_LANCZOS4 extraction, official taxonomy
system prompt, grounded <think>...</think> artifact tag parsing, and continuous
p(Fake) verdict-logit probability scoring for ROC-AUC evaluation.
"""

import os
import re
import math
import shutil
import tempfile
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

from pipeline.utils.logging import get_logger

logger = get_logger("skyra_detector")

SKYRA_RL_MODEL_ID = "JoeLeelyf/Skyra-RL"
SKYRA_SFT_MODEL_ID = "JoeLeelyf/Skyra-SFT"

SKYRA_SYSTEM_PROMPT = """\nYou are an expert AI video analyst. Your primary task is to review a sequence of video frames and provide a step-by-step analysis of their authenticity.\n\nYou MUST output your entire analysis using the following structure:\n1.  A `<think>...</think>` block containing your detailed reasoning.\n2.  An `<answer>...</answer>` block containing the final, one-word verdict: 'Fake' or 'Real'.\n\nInside the `<think>` block, you MUST:\n1.  Start by briefly describing the overall content of the video frames.\n2.  Follow a detailed, step-by-step "discovery" or "verification" process.\n3.  When you identify an artifact (or clear a region), you MUST use a valid L3 Category Name from the "Artifact Category Definitions" provided below.\n4.  You MUST embed your finding using the following exact tag structure:\n    <type>L3 Category Name</type> in <t>[startTime, endTime]</t> at <bbox>[x1, y1, x2, y2]</bbox>\n5.  If multiple artifacts are present, you must find and tag all of them in temporal order.\n6.  Your entire reasoning process must be self-contained\n\n---\n## Artifact Category Definitions (Valid L3 Categories for the <type> tag)\n\n### 1. Low-Level Forgery\n* **1.1 Texture Anomaly**:\n    * <type>Structure Anomaly</type>\n    * <type>Texture Jittering</type>\n    * <type>Unnatural Blur</type>\n* **1.2 Color and Lighting Anomaly**:\n    * <type>Color Over-saturation</type>\n    * <type>Lighting Inconsistency</type>\n* **1.3 Move Forgery**:\n    * <type>Camera Motion Inconsistency</type>\n\n### 2. Violation of Laws\n* **2.1 Object Inconsistency**:\n    * <type>Abnormal Object Disappearance</type>\n    * <type>Abnormal Object Appearance</type>\n    * <type>Person Identity Inconsistency</type>\n    * <type>General Object Identity Inconsistency</type>\n    * <type>Shape Distortion</type>\n* **2.2 Interaction Inconsistency**:\n    * <type>Abnormal Rigid-Body Crossing</type>\n    * <type>Abnormal Multi-Object Merging</type>\n    * <type>Abnormal Object Splitting</type>\n    * <type>General Interaction Anomaly</type>\n* **2.3 Unnatural Movement**:\n    * <type>Unnatural Human Movement</type>\n    * <type>Unnatural Animal Movement</type>\n    * <type>Unnatural General Object Movement</type>\n* **2.4 Violation of Causality Law**:\n    * <type>Violation of Physical Law</type>\n    * <type>Violation of General Causality Law</type>\n* **2.5 Violation of Commonsense**:\n    * <type>Abnormal Human Body Structure</type>\n    * <type>Abnormal General Object Structure</type>\n    * <type>Text Distortion</type>\n"""


def build_skyra_user_prompt(frame_paths: List[str], timestamps: List[float]) -> str:
    """Build user prompt matching JoeLeelyf/Skyra/eval/inference_end2end/model_engine.py."""
    lines = ["Here are the video frames and their corresponding timestamps:"]
    for ts, _ in zip(timestamps, frame_paths):
        lines.append(f"[T={ts:.2f}s] <image>")
    lines.append(
        "\nPlease analyze the video frames, determine if the video is "
        "real or fake, and provide your reasoning."
    )
    return "\n".join(lines)


def build_skyra_messages(
    frame_paths: List[str],
    timestamps: List[float],
    min_pixels: int = 224 * 224,
    max_pixels: int = 1280 * 28 * 28,
) -> List[Dict[str, Any]]:
    """Build interleaved Qwen2.5-VL chat messages for Skyra inference."""
    user_prompt = build_skyra_user_prompt(frame_paths, timestamps)
    user_content: List[Dict[str, Any]] = []
    frame_path_iter = iter(frame_paths)
    text_parts = re.split(r"<image>", user_prompt)

    for i, text_part in enumerate(text_parts):
        if text_part.strip():
            user_content.append({"type": "text", "text": text_part})
        if i < len(text_parts) - 1:
            try:
                user_content.append({
                    "type": "image",
                    "image": next(frame_path_iter),
                    "min_pixels": min_pixels,
                    "max_pixels": max_pixels,
                })
            except StopIteration:
                break

    return [
        {"role": "system", "content": SKYRA_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def parse_skyra_answer(response: str) -> str:
    """Extract 'Fake', 'Real', or 'Error' verdict from Skyra response text."""
    if not response:
        return "Error"
    match = re.search(r"<answer>(.*?)</answer>", response, re.DOTALL | re.IGNORECASE)
    if match:
        answer = match.group(1).strip()
        if "fake" in answer.lower():
            return "Fake"
        if "real" in answer.lower():
            return "Real"
        return answer or "Error"

    # Fallback: check trailing text for an explicit standalone verdict
    tail = response.strip()[-120:]
    matches = re.findall(r"\b(fake|real)\b", tail, re.IGNORECASE)
    if matches:
        return "Fake" if matches[-1].lower() == "fake" else "Real"
    return "Error"


def extract_skyra_think(response: str) -> str:
    """Extract the <think>...</think> reasoning block if present."""
    if not response:
        return ""
    match = re.search(r"<think>(.*?)</think>", response, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return response.strip()


def extract_skyra_artifacts(response: str) -> List[Dict[str, str]]:
    """Parse grounded <type>... in <t>... at <bbox>... tags from Skyra CoT output."""
    if not response:
        return []
    pattern = re.compile(
        r"<type>(.*?)</type>\s*in\s*<t>(.*?)</t>\s*at\s*<bbox>(.*?)</bbox>",
        re.DOTALL | re.IGNORECASE,
    )
    artifacts: List[Dict[str, str]] = []
    for m in pattern.finditer(response):
        artifacts.append({
            "type": m.group(1).strip(),
            "time": m.group(2).strip(),
            "bbox": m.group(3).strip(),
        })
    return artifacts


def _logsumexp_1d(vals: np.ndarray) -> float:
    if len(vals) == 0:
        return -1e9
    m = float(np.max(vals))
    return m + math.log(float(np.sum(np.exp(vals - m))))


def compute_verdict_prob_from_logits(
    logits_vec: np.ndarray,
    fake_token_ids: List[int],
    real_token_ids: List[int],
) -> float:
    """Compute calibrated 2-way softmax probability p(Fake) from raw LM logits."""
    arr = np.asarray(logits_vec, dtype=np.float64)
    v_fake = [i for i in fake_token_ids if 0 <= i < len(arr)]
    v_real = [i for i in real_token_ids if 0 <= i < len(arr)]
    if not v_fake or not v_real:
        return 0.50

    log_fake = _logsumexp_1d(arr[v_fake])
    log_real = _logsumexp_1d(arr[v_real])
    diff = max(-40.0, min(40.0, log_real - log_fake))
    p_fake = 1.0 / (1.0 + math.exp(diff))
    return float(max(1e-5, min(1.0 - 1e-5, p_fake)))


def _resize_short_side_256p(frame_bgr: np.ndarray, short_side: int = 256) -> np.ndarray:
    import cv2

    h, w = frame_bgr.shape[:2]
    if h < w:
        new_h = short_side
        new_w = max(1, int(w * (short_side / max(1, h))))
    else:
        new_w = short_side
        new_h = max(1, int(h * (short_side / max(1, w))))
    return cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)


def extract_uniform_frames_256p(
    video_path: str,
    num_frames: int = 16,
    short_side: int = 256,
    frame_paths_override: Optional[List[str]] = None,
) -> Tuple[str, List[str], List[float]]:
    """
    Extract up to num_frames uniformly sampled frames, resize short side to
    short_side (256px) with LANCZOS4, and write PNGs to a temporary directory.
    Returns (temp_dir, frame_paths, timestamps_sec).
    """
    import cv2

    temp_dir = tempfile.mkdtemp(prefix="skyra_frames_")
    saved_paths: List[str] = []
    timestamps: List[float] = []

    if frame_paths_override:
        total = len(frame_paths_override)
        if total == 0:
            raise ValueError(f"Empty frame_paths_override for '{video_path}'.")
        if total <= num_frames:
            indices = list(range(total))
        else:
            indices = [int(round(i * (total - 1) / (num_frames - 1))) for i in range(num_frames)]
        for k, idx in enumerate(indices, start=1):
            img = cv2.imread(frame_paths_override[idx])
            if img is None:
                continue
            resized = _resize_short_side_256p(img, short_side=short_side)
            out_p = os.path.join(temp_dir, f"{k}.png")
            cv2.imwrite(out_p, resized)
            saved_paths.append(os.path.abspath(out_p))
            timestamps.append(float(idx))
        if not saved_paths:
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise ValueError(f"Failed to read any frames from '{video_path}'.")
        return temp_dir, saved_paths, timestamps

    # Single-image media fallback
    ext = os.path.splitext(video_path)[1].lower()
    if ext in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
        img = cv2.imread(video_path)
        if img is None:
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise ValueError(f"Cannot read image: {video_path}")
        resized = _resize_short_side_256p(img, short_side=short_side)
        out_p = os.path.join(temp_dir, "1.png")
        cv2.imwrite(out_p, resized)
        return temp_dir, [os.path.abspath(out_p)], [0.0]

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise ValueError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frames_bgr: List[Tuple[int, np.ndarray]] = []
    if total_frames > 0:
        if total_frames <= num_frames:
            indices = list(range(total_frames))
        else:
            indices = [int(round(i * (total_frames - 1) / (num_frames - 1))) for i in range(num_frames)]
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret and frame is not None:
                frames_bgr.append((idx, frame))

    # Sequential fallback if container seek metadata was unreliable
    if not frames_bgr:
        cap.release()
        cap = cv2.VideoCapture(video_path)
        all_decoded: List[np.ndarray] = []
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            all_decoded.append(frame)
        if all_decoded:
            total = len(all_decoded)
            if total <= num_frames:
                indices = list(range(total))
            else:
                indices = [int(round(i * (total - 1) / (num_frames - 1))) for i in range(num_frames)]
            frames_bgr = [(idx, all_decoded[idx]) for idx in indices]

    cap.release()

    if not frames_bgr:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise ValueError(f"No readable frames extracted from video: {video_path}")

    for k, (idx, frame) in enumerate(frames_bgr, start=1):
        resized = _resize_short_side_256p(frame, short_side=short_side)
        out_p = os.path.join(temp_dir, f"{k}.png")
        cv2.imwrite(out_p, resized)
        saved_paths.append(os.path.abspath(out_p))
        timestamps.append(idx / fps)

    return temp_dir, saved_paths, timestamps


class SkyraVideoDetector:
    """
    Full-video Multimodal LLM detector wrapping JoeLeelyf/Skyra-RL or Skyra-SFT.
    Exposes `is_video_model = True` so multi-method benchmarks route whole videos
    directly without SCRFD cropping.
    """

    is_video_model: bool = True

    def __init__(
        self,
        model_id: str = SKYRA_RL_MODEL_ID,
        backend: str = "transformers",
        load_in_4bit: bool = False,
        num_frames: int = 16,
        short_side: int = 256,
        max_new_tokens: int = 1024,
        tensor_parallel_size: Optional[int] = None,
    ):
        self.model_id = model_id
        self.backend = backend.lower().strip()
        self.load_in_4bit = bool(load_in_4bit)
        self.num_frames = int(num_frames)
        self.short_side = int(short_side)
        self.max_new_tokens = int(max_new_tokens)
        self.tensor_parallel_size = tensor_parallel_size

        self.model: Any = None
        self.llm: Any = None
        self.processor: Any = None
        self.sampling_params: Any = None
        self.fake_token_ids: List[int] = []
        self.real_token_ids: List[int] = []

        self._load_model()

    def _collect_verdict_token_ids(self) -> None:
        tok = getattr(self.processor, "tokenizer", None)
        if tok is None:
            return
        fake_ids, real_ids = set(), set()
        for w in ["Fake", " Fake", "fake", " fake"]:
            ids = tok.encode(w, add_special_tokens=False)
            if len(ids) == 1:
                fake_ids.add(ids[0])
        for w in ["Real", " Real", "real", " real"]:
            ids = tok.encode(w, add_special_tokens=False)
            if len(ids) == 1:
                real_ids.add(ids[0])
        self.fake_token_ids = sorted(fake_ids)
        self.real_token_ids = sorted(real_ids)

    def _load_model(self) -> None:
        import torch
        from transformers import AutoProcessor

        # Native hardware BF16 is only available on Ampere (sm_80)+;
        # Turing (T4, sm_75) and Pascal (P100, sm_60) lack BF16 Tensor Cores and MUST use FP16.
        cc_major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
        use_bf16 = cc_major >= 8
        torch_dtype = torch.bfloat16 if use_bf16 else torch.float16

        if self.backend == "vllm":
            from vllm import LLM, SamplingParams

            tp = self.tensor_parallel_size or max(1, torch.cuda.device_count())
            logger.info(f"Loading Skyra via vLLM from '{self.model_id}' (tp={tp}, dtype={'bfloat16' if use_bf16 else 'half'})...")
            self.llm = LLM(
                model=self.model_id,
                dtype="bfloat16" if use_bf16 else "half",
                tensor_parallel_size=tp,
                max_model_len=8192,
                gpu_memory_utilization=0.85,
                limit_mm_per_prompt={"image": max(16, self.num_frames), "video": 0},
            )
            self.processor = AutoProcessor.from_pretrained(self.model_id)
            self.sampling_params = SamplingParams(
                temperature=0.0,
                top_p=1.0,
                max_tokens=self.max_new_tokens,
                logprobs=20,
            )
            self.model = self.llm
            self._collect_verdict_token_ids()
            logger.info(f"Successfully loaded Skyra vLLM engine '{self.model_id}'.")
            return

        from transformers import Qwen2_5_VLForConditionalGeneration

        logger.info(
            f"Loading Skyra via transformers from '{self.model_id}' "
            f"(4bit={self.load_in_4bit}, dtype={torch_dtype}, cc_major={cc_major})..."
        )
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        load_kwargs: Dict[str, Any] = {
            "device_map": "auto",
            "low_cpu_mem_usage": True,
            "attn_implementation": "sdpa",
        }
        if torch.cuda.is_available() and not self.load_in_4bit:
            n_gpus = torch.cuda.device_count()
            total_vram_gb = sum(
                torch.cuda.get_device_properties(i).total_memory / (1024 ** 3)
                for i in range(n_gpus)
            )
            if total_vram_gb >= 20.0:
                load_kwargs["max_memory"] = {
                    i: f"{max(1, int(torch.cuda.get_device_properties(i).total_memory / (1024 ** 3)) - 1)}GiB"
                    for i in range(n_gpus)
                }

        if self.load_in_4bit:
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch_dtype,
            )
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_id, **load_kwargs
            ).eval()
        else:
            try:
                self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    self.model_id, dtype=torch_dtype, **load_kwargs
                ).eval()
            except TypeError:
                self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    self.model_id, torch_dtype=torch_dtype, **load_kwargs
                ).eval()

        self._collect_verdict_token_ids()
        actual_dtype = next(self.model.parameters()).dtype
        dev_map = getattr(self.model, "hf_device_map", None)
        dev_summary = sorted({str(v) for v in dev_map.values()}) if isinstance(dev_map, dict) else [str(next(self.model.parameters()).device)]
        logger.info(f"Loaded '{self.model_id}' | param dtype={actual_dtype} | devices={dev_summary}")
        if any(d in {"cpu", "disk"} for d in dev_summary):
            logger.warning(
                f"Skyra offloaded layers to {dev_summary}! Inference will be slow; pass --skyra-4bit for single-GPU execution."
            )

    def _extract_score_from_transformers_output(
        self,
        gen_token_ids: List[int],
        step_scores: Tuple[Any, ...],
        verdict: str,
    ) -> float:
        tok = getattr(self.processor, "tokenizer", None)
        if tok is not None and step_scores and self.fake_token_ids and self.real_token_ids:
            # Scan backwards for the first token inside <answer>...</answer> whose ID is a verdict token
            for idx in range(len(gen_token_ids) - 1, -1, -1):
                tid = int(gen_token_ids[idx])
                if tid in self.fake_token_ids or tid in self.real_token_ids:
                    prefix = tok.decode(gen_token_ids[max(0, idx - 8):idx], skip_special_tokens=True)
                    if "<answer>" in prefix or idx >= len(gen_token_ids) - 6:
                        if idx < len(step_scores):
                            logits_vec = step_scores[idx][0].detach().float().cpu().numpy()
                            p_fake = compute_verdict_prob_from_logits(
                                logits_vec, self.fake_token_ids, self.real_token_ids
                            )
                            if verdict == "Fake" and p_fake < 0.50:
                                return 0.95
                            if verdict == "Real" and p_fake > 0.50:
                                return 0.05
                            return p_fake

        if verdict == "Fake":
            return 0.95
        if verdict == "Real":
            return 0.05
        return 0.50

    def _extract_score_from_vllm_output(self, completion_output: Any, verdict: str) -> float:
        logprobs_list = getattr(completion_output, "logprobs", None)
        token_ids = getattr(completion_output, "token_ids", None)
        if logprobs_list and token_ids and self.fake_token_ids and self.real_token_ids:
            for idx in range(len(token_ids) - 1, -1, -1):
                tid = int(token_ids[idx])
                if tid in self.fake_token_ids or tid in self.real_token_ids:
                    lp_dict = logprobs_list[idx] or {}
                    fake_lps = [lp_dict[t].logprob for t in self.fake_token_ids if t in lp_dict]
                    real_lps = [lp_dict[t].logprob for t in self.real_token_ids if t in lp_dict]
                    if fake_lps and real_lps:
                        diff = max(-40.0, min(40.0, max(real_lps) - max(fake_lps)))
                        p_fake = 1.0 / (1.0 + math.exp(diff))
                        if verdict == "Fake" and p_fake < 0.50:
                            return 0.95
                        if verdict == "Real" and p_fake > 0.50:
                            return 0.05
                        return float(max(1e-5, min(1.0 - 1e-5, p_fake)))
                    break

        if verdict == "Fake":
            return 0.95
        if verdict == "Real":
            return 0.05
        return 0.50

    def predict_video(
        self,
        video_path: str,
        frame_paths: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Run Skyra CoT + verdict inference on one video and return score & grounded artifacts."""
        import torch
        from qwen_vl_utils import process_vision_info

        tmp_dir: Optional[str] = None
        inputs: Any = None
        gen_out: Any = None
        try:
            tmp_dir, extracted_paths, timestamps = extract_uniform_frames_256p(
                video_path=video_path,
                num_frames=self.num_frames,
                short_side=self.short_side,
                frame_paths_override=frame_paths,
            )
            messages = build_skyra_messages(extracted_paths, timestamps)
            prompt = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

            if self.backend == "vllm":
                image_inputs, _, video_kwargs = process_vision_info(
                    messages, return_video_kwargs=True
                )
                mm_data = {"image": image_inputs} if image_inputs is not None else {}
                llm_inputs = {
                    "prompt": prompt,
                    "multi_modal_data": mm_data,
                    "mm_processor_kwargs": video_kwargs,
                }
                outputs = self.llm.generate([llm_inputs], sampling_params=self.sampling_params, use_tqdm=False)
                comp = outputs[0].outputs[0]
                raw_text = comp.text
                verdict = parse_skyra_answer(raw_text)
                score = self._extract_score_from_vllm_output(comp, verdict)
            else:
                image_inputs, video_inputs = process_vision_info(messages)
                inputs = self.processor(
                    text=[prompt],
                    images=image_inputs,
                    videos=video_inputs,
                    padding=True,
                    return_tensors="pt",
                )
                target_device = next(self.model.parameters()).device
                inputs = inputs.to(target_device)

                with torch.inference_mode():
                    gen_out = self.model.generate(
                        **inputs,
                        max_new_tokens=self.max_new_tokens,
                        do_sample=False,
                        use_cache=True,
                        return_dict_in_generate=True,
                        output_scores=True,
                    )

                in_len = inputs.input_ids.shape[1]
                gen_ids_tensor = gen_out.sequences[0][in_len:]
                gen_token_ids = [int(t) for t in gen_ids_tensor.tolist()]
                raw_text = self.processor.tokenizer.decode(
                    gen_token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )
                verdict = parse_skyra_answer(raw_text)
                score = self._extract_score_from_transformers_output(
                    gen_token_ids, gen_out.scores, verdict
                )

            return {
                "score": round(float(score), 5),
                "verdict": verdict,
                "reasoning": extract_skyra_think(raw_text),
                "artifacts": extract_skyra_artifacts(raw_text),
                "raw_response": raw_text,
            }
        except Exception as e:
            logger.warning(f"Skyra inference failed on '{video_path}': {e}")
            return {
                "score": 0.50,
                "verdict": "Error",
                "reasoning": f"Inference error: {e}",
                "artifacts": [],
                "raw_response": "",
            }
        finally:
            del inputs, gen_out
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if tmp_dir:
                shutil.rmtree(tmp_dir, ignore_errors=True)
