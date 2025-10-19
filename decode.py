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
                 cache_maxsize=16):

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
                 cache_maxsize=16):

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
            rgb_container = de.VideoReader(file_path)
            try:
                if self._cache_maxsize:
                    self._vr_cache[file_path] = rgb_container
            except Exception:
                pass
        if flow_container is None:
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