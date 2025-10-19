'''
Author       : Thyssen Wen
Date         : 2022-05-18 15:26:05
LastEditors  : Thyssen Wen
LastEditTime : 2022-05-18 15:29:15
Description  : feature decode
FilePath     : /ETESVS/loader/decode/decode.py
'''
import numpy as np
import decord as de
from collections import OrderedDict
from ..builder import DECODE
from typing import List

# Optional OpenCV backend (useful for testing HDD stability)
try:
    import cv2
except Exception:
    cv2 = None


class _OpenCVVideoReader:
    """A minimal, decord-like VideoReader backed by OpenCV.
    Supports __len__, __getitem__(idx)->np.ndarray (H,W,C,RGB), and get_batch(indices)->np.ndarray.
    Random access seeks via CAP_PROP_POS_FRAMES (slow but robust for testing).
    """
    def __init__(self, file_path: str):
        if cv2 is None:
            raise RuntimeError("OpenCV backend requested but cv2 is not available")
        self._path = file_path
        self._cap = cv2.VideoCapture(file_path)
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open video with OpenCV: {file_path}")
        # Some containers may return float; ensure int
        self._len = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    def __len__(self) -> int:
        return self._len

    def _read_at(self, idx: int):
        # Guard
        if idx < 0 or (self._len > 0 and idx >= self._len):
            raise IndexError(f"Frame index out of range: {idx} (len={self._len})")
        # Seek then read
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"OpenCV failed to read frame at idx={idx}")
        # BGR -> RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return frame

    def __getitem__(self, idx: int):
        return self._read_at(idx)

    def get_batch(self, indices: List[int]):
        bufs = []
        for i in indices:
            try:
                bufs.append(self._read_at(int(i)))
            except Exception:
                # Fill with black if a frame is missing
                if len(bufs) > 0:
                    pad = np.zeros_like(bufs[-1])
                else:
                    pad = np.zeros((240, 320, 3), dtype=np.uint8)
                bufs.append(pad)
        return np.stack(bufs, axis=0)

@DECODE.register()
class FeatureDecoder():
    """
    Decode mp4 file to frames.
    Args:
        filepath: the file path of mp4 file
    """
    def __init__(self,
                 backend='numpy',
                 is_transpose=False):

        self.backend = backend
        self.is_transpose = is_transpose

    def __call__(self, results):
        """
        Perform mp4 decode operations.
        return:
            List where each item is a numpy array after decoder.
        """
        file_path = results['filename']
        results['format'] = 'feature'

        feature = np.load(file_path)
        if self.is_transpose is True:
            feature = feature.T
        feature_len = feature.shape[-1]
        results['frames'] = feature
        results['frames_len'] = results['raw_labels'].shape[0]
        results['feature_len'] = feature_len
        
        return results

@DECODE.register()
class VideoDecoder():
    """
    Decode mp4 file to frames.
    Args:
        filepath: the file path of mp4 file
    """
    def __init__(self,
                 backend='decord',
                 cache_maxsize=2):

        self.backend = backend
        # Lightweight per-process LRU cache for VideoReader to avoid
        # reopening the same file for each sliding window.
        # Key: file_path, Val: decord.VideoReader
        self._vr_cache = OrderedDict()
        self._cache_maxsize = int(cache_maxsize) if cache_maxsize is not None else 0

    def __call__(self, results):
        """
        Perform mp4 decode operations.
        return:
            List where each item is a numpy array after decoder.
        """
        # Ensure decord bridge is set in the current worker/process
        try:
            from decord import bridge as decord_bridge
            decord_bridge.set_bridge('torch')
        except Exception:
            pass
        file_path = results['filename']
        results['format'] = 'video'
        results['backend'] = self.backend

        # Reuse cached VideoReader if available
        container = None
        try:
            if self._cache_maxsize and file_path in self._vr_cache:
                container = self._vr_cache.pop(file_path)
                # re-insert to mark as most-recently-used
                self._vr_cache[file_path] = container
        except Exception:
            container = None
        if container is None:
            # Choose backend
            if str(self.backend).lower() == 'opencv':
                container = _OpenCVVideoReader(file_path)
            else:
                container = de.VideoReader(file_path)
            try:
                if self._cache_maxsize:
                    self._vr_cache[file_path] = container
                    # evict LRU
                    while len(self._vr_cache) > self._cache_maxsize:
                        try:
                            self._vr_cache.popitem(last=False)
                        except Exception:
                            break
            except Exception:
                pass
        video_len = len(container)
        results['frames'] = container
        results['frames_len'] = results['raw_labels'].shape[0]
        results['video_len'] = video_len
        
        return results

@DECODE.register()
class RGBFlowVideoDecoder():
    """
    Decode mp4 file to frames.
    Args:
        filepath: the file path of mp4 file
    """
    def __init__(self,
                 backend='decord',
                 cache_maxsize=2):

        self.backend = backend
        self._vr_cache = OrderedDict()
        self._cache_maxsize = int(cache_maxsize) if cache_maxsize is not None else 0

    def __call__(self, results):
        """
        Perform mp4 decode operations.
        return:
            List where each item is a numpy array after decoder.
        """
        # Ensure decord bridge is set in the current worker/process
        try:
            from decord import bridge as decord_bridge
            decord_bridge.set_bridge('torch')
        except Exception:
            pass
        file_path = results['filename']
        flow_path = results['flow_path']
        results['format'] = 'video'
        results['backend'] = self.backend
        # Reuse cached readers when possible
        rgb_container = None
        flow_container = None
        try:
            if self._cache_maxsize and file_path in self._vr_cache:
                rgb_container = self._vr_cache.pop(file_path)
                self._vr_cache[file_path] = rgb_container
        except Exception:
            rgb_container = None
        try:
            if self._cache_maxsize and flow_path in self._vr_cache:
                flow_container = self._vr_cache.pop(flow_path)
                self._vr_cache[flow_path] = flow_container
        except Exception:
            flow_container = None
        if rgb_container is None:
            if str(self.backend).lower() == 'opencv':
                rgb_container = _OpenCVVideoReader(file_path)
            else:
                rgb_container = de.VideoReader(file_path)
            try:
                if self._cache_maxsize:
                    self._vr_cache[file_path] = rgb_container
            except Exception:
                pass
        if flow_container is None:
            if str(self.backend).lower() == 'opencv':
                flow_container = _OpenCVVideoReader(flow_path)
            else:
                flow_container = de.VideoReader(flow_path)
            try:
                if self._cache_maxsize:
                    self._vr_cache[flow_path] = flow_container
            except Exception:
                pass
        # Evict if over size
        try:
            while len(self._vr_cache) > self._cache_maxsize:
                self._vr_cache.popitem(last=False)
        except Exception:
            pass
        video_len = len(rgb_container)
        results['rgb_frames'] = rgb_container
        results['flow_frames'] = flow_container
        results['frames_len'] = results['raw_labels'].shape[0]
        results['video_len'] = video_len
        
        return results