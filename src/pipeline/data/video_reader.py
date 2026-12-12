"""
Video decoding and temporal frame extraction.
"""

import os
import numpy as np
from dataclasses import dataclass
from typing import List, Generator, Optional
from ..utils.logging import get_logger

logger = get_logger("video_reader")

@dataclass
class SampledFrame:
    """Metadata container for an extracted video frame."""
    frame_index: int
    timestamp_sec: float
    image_bgr: np.ndarray

class VideoReader:
    """Decodes video files and performs uniform temporal frame sampling."""
    
    def __init__(self, video_path: str):
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")
        self.video_path = video_path
        
        try:
            import cv2
            self._cap = cv2.VideoCapture(video_path)
            if not self._cap.isOpened():
                raise ValueError(f"Unable to open video: {video_path}")
            self.total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.fps = float(self._cap.get(cv2.CAP_PROP_FPS))
            if self.fps <= 0:
                self.fps = 25.0
            self.duration_sec = self.total_frames / self.fps if self.total_frames > 0 else 0.0
            self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self._cap.release()
        except ImportError:
            self.total_frames = 0
            self.fps = 25.0
            self.duration_sec = 0.0
            self.width = 0
            self.height = 0
        
    def sample_uniform(self, max_frames: int = 32) -> List[SampledFrame]:
        """Sample frames uniformly throughout the video duration."""
        try:
            import cv2
        except ImportError:
            logger.error("cv2 is required for video frame sampling.")
            return []
            
        if self.total_frames <= 0:
            return []
            
        if self.total_frames <= max_frames:
            target_indices = list(range(self.total_frames))
        else:
            target_indices = np.linspace(0, self.total_frames - 1, max_frames, dtype=int).tolist()
            
        target_set = set(target_indices)
        frames: List[SampledFrame] = []
        
        cap = cv2.VideoCapture(self.video_path)
        curr_idx = 0
        while cap.isOpened() and len(frames) < len(target_indices):
            ret, frame = cap.read()
            if not ret:
                break
            if curr_idx in target_set:
                ts = curr_idx / self.fps
                frames.append(SampledFrame(frame_index=curr_idx, timestamp_sec=ts, image_bgr=frame))
            curr_idx += 1
            
        cap.release()
        return frames

    def sample_paired_temporal(self, num_anchors: int = 8, pair_stride: int = 2) -> List[SampledFrame]:
        """
        Sample consecutive frame pairs anchored uniformly across the video so a temporal
        head sees both global timeline coverage and local frame-to-frame motion/flicker.
        """
        try:
            import cv2
        except ImportError:
            logger.error("cv2 is required for video frame sampling.")
            return []

        if self.total_frames <= 0:
            return []

        target_count = max(1, int(num_anchors) * 2)
        if self.total_frames <= target_count:
            target_indices = list(range(self.total_frames))
        else:
            stride = max(1, int(pair_stride))
            max_anchor = max(0, self.total_frames - 1 - stride)
            anchors = np.linspace(0, max_anchor, max(1, int(num_anchors)), dtype=int).tolist()
            idx_set = set()
            for a in anchors:
                idx_set.add(int(a))
                idx_set.add(min(self.total_frames - 1, int(a) + stride))
            # Top up deterministically if close anchors collided after rounding
            if len(idx_set) < min(self.total_frames, target_count):
                for cand in np.linspace(0, self.total_frames - 1, target_count * 2, dtype=int).tolist():
                    idx_set.add(int(cand))
                    if len(idx_set) >= min(self.total_frames, target_count):
                        break
            target_indices = sorted(idx_set)[:target_count]

        target_set = set(target_indices)
        frames: List[SampledFrame] = []
        cap = cv2.VideoCapture(self.video_path)
        curr_idx = 0
        max_needed = target_indices[-1]
        while cap.isOpened() and curr_idx <= max_needed and len(frames) < len(target_indices):
            ret, frame = cap.read()
            if not ret:
                break
            if curr_idx in target_set:
                ts = curr_idx / self.fps
                frames.append(SampledFrame(frame_index=curr_idx, timestamp_sec=ts, image_bgr=frame))
            curr_idx += 1

        cap.release()
        return frames

    def get_frame_by_index(self, frame_index: int) -> Optional[SampledFrame]:
        """Extract a single frame by its zero-based frame index."""
        try:
            import cv2
        except ImportError:
            logger.error("cv2 is required for video frame sampling.")
            return None

        if frame_index < 0 or (self.total_frames > 0 and frame_index >= self.total_frames):
            logger.warning(f"Frame index {frame_index} out of range [0, {self.total_frames - 1}]")
            return None

        cap = cv2.VideoCapture(self.video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ret, frame = cap.read()
        cap.release()

        if not ret or frame is None:
            return None

        ts = frame_index / self.fps
        return SampledFrame(frame_index=frame_index, timestamp_sec=ts, image_bgr=frame)

    def get_frame_by_timestamp(self, timestamp_sec: float) -> Optional[SampledFrame]:
        """Extract a single frame closest to the specified timestamp in seconds."""
        if self.duration_sec > 0 and (timestamp_sec < 0 or timestamp_sec > self.duration_sec):
            logger.warning(f"Timestamp {timestamp_sec:.2f}s out of range [0, {self.duration_sec:.2f}s]")
        frame_idx = int(round(timestamp_sec * self.fps))
        return self.get_frame_by_index(frame_idx)
