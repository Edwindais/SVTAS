'''
Author       : Thyssen Wen
Date         : 2022-05-18 15:32:33
LastEditors  : Thyssen Wen
LastEditTime : 2022-07-18 22:41:25
Description  : Raw frame sampler
FilePath     : /ETESVS/loader/sampler/frame_sampler.py
'''
import numpy as np
import random
from PIL import Image
import logging
from ..builder import SAMPLER

# Optional: torch for decord bridge safe path
try:
    import torch
except Exception:  # torch may not be needed at import-time
    torch = None

# 尝试使用 decord 的 torch bridge，避免 NDArray.asnumpy 的阻塞、大拷贝
try:
    from decord import bridge as decord_bridge
    decord_bridge.set_bridge('torch')  # get_batch 返回 torch.Tensor
except Exception:
    pass


def _to_numpy_batch(frames_select):
    """Safely convert a decord batch (NDArray or torch.Tensor) to numpy array.
    Returns None if conversion fails.
    """
    try:
        # decord NDArray path
        if hasattr(frames_select, 'asnumpy'):
            return frames_select.asnumpy()
    except Exception:
        # fallthrough to other paths
        pass
    try:
        # torch bridge path
        if torch is not None and torch.is_tensor(frames_select):
            return frames_select.detach().cpu().numpy()
    except Exception:
        pass
    try:
        # best-effort
        return np.array(frames_select)
    except Exception:
        return None


def _get_numpy_frames_by_index(container, frames_idx):
    """Try batch fetch first; if it fails, fetch frame-by-frame safely.
    Returns numpy array (N,H,W,C) or None.
    """
    if not frames_idx:
        return None
    # Try batch path
    try:
        frames_select = container.get_batch(frames_idx)
        np_frames = _to_numpy_batch(frames_select)
        if np_frames is not None:
            return np_frames
    except Exception:
        np_frames = None
    # Fallback: iteratively fetch to avoid decoder deadlock
    bufs = []
    for pos, idx in enumerate(frames_idx):
        try:
            fr = container[idx]
            if hasattr(fr, 'asnumpy'):
                arr = fr.asnumpy()
            elif torch is not None and torch.is_tensor(fr):
                arr = fr.detach().cpu().numpy()
            else:
                arr = np.array(fr)
            if arr is None:
                logging.warning(f"[FrameSampler] Failed to convert frame at global_idx={idx} (pos={pos}/{len(frames_idx)}): got None array")
                continue
            bufs.append(arr)
        except Exception as e:
            logging.warning(f"[FrameSampler] Read frame failed at global_idx={idx} (pos={pos}/{len(frames_idx)}): {e}")
            continue
    try:
        if len(bufs) > 0:
            return np.stack(bufs, axis=0)
    except Exception:
        pass
    return None


def _frames_to_pil_list(np_frames, channel_mode="RGB", pre_size=None):
    """Convert a numpy batch (N, H, W, C) to a list of PIL Images.
    Assumes uint8 in [0,255], auto-casts if needed.
    """
    imgs = []
    if np_frames is None:
        return imgs
    # Ensure correct dtype/range
    if np_frames.dtype != np.uint8:
        np_frames = np.clip(np_frames, 0, 255).astype(np.uint8)
    for i in range(np_frames.shape[0]):
        img = Image.fromarray(np_frames[i], mode=channel_mode)
        if pre_size is not None:
            # pre_size expects (H, W) or (W, H). PIL expects (W, H).
            if isinstance(pre_size, (list, tuple)) and len(pre_size) == 2:
                # accept both [H, W] or [W, H] forms; if first is larger, assume it's H
                h, w = int(pre_size[0]), int(pre_size[1])
                # PIL needs (W, H)
                img = img.resize((w, h), Image.BILINEAR)
            elif isinstance(pre_size, int):
                img = img.resize((pre_size, pre_size), Image.BILINEAR)
        imgs.append(img)
    return imgs

class VideoFrameSample():
    def __init__(self, mode='random'):
        assert mode in ['random', 'uniform', 'linspace', 'random_choice'], 'not support mode'
        self.mode = mode
    
    def random_sample(self, start_idx, end_idx, sample_rate):
        # Guard invalid ranges and sample_rate
        if sample_rate is None or sample_rate <= 0:
            sample_rate = 1
        if end_idx <= start_idx:
            return []
        # Randomly choose the same number of indices as uniform sampling would yield
        try:
            sample_idx = list(
                random.sample(list(range(start_idx, end_idx)),
                              len(list(range(start_idx, end_idx, sample_rate))))
            )
        except ValueError:
            # If population smaller than sample size, fall back to uniform
            sample_idx = list(range(start_idx, end_idx, sample_rate))
        sample_idx.sort()
        return sample_idx

    def uniform_sample(self, start_idx, end_idx, sample_rate):
        return list(range(start_idx, end_idx, sample_rate))
    
    def linspace_sample(self, start_idx, end_idx, sample_num):
        return list(np.ceil(np.linspace(start_idx, end_idx, num=sample_num)).astype(np.int64))
    
    def random_choice_sample(self, start_idx, end_idx, sample_num):
        return list(random.sample(range(start_idx, end_idx), sample_num))

    def __call__(self, start_idx, end_idx, sample_rate):
        if self.mode == 'random':
            return self.random_sample(start_idx, end_idx, sample_rate)
        elif self.mode == 'uniform':
            return self.uniform_sample(start_idx, end_idx, sample_rate)
        elif self.mode == 'linspace':
            return self.linspace_sample(start_idx, end_idx, sample_rate)
        elif self.mode == 'random_choice':
            return self.random_choice_sample(start_idx, end_idx, sample_rate)
        else:
            raise NotImplementedError

@SAMPLER.register()
class VideoStreamSampler():
    """
    Sample frames id.
    Returns:
        frames_idx: the index of sampled #frames.
    """

    def __init__(self,
                 is_train=False,
                 sample_rate=4,
                 clip_seg_num=15,
                 sliding_window=60,
                 ignore_index=-100,
                 channel_mode="RGB",
                 sample_mode='random',
                 pre_resize=None
                 ):
        self.sample_rate = sample_rate
        self.is_train = is_train
        self.clip_seg_num = clip_seg_num
        self.sliding_window = sliding_window
        self.ignore_index = ignore_index
        self.channel_mode = channel_mode
        self.sample = VideoFrameSample(mode = sample_mode)
        # Optional early downscale to reduce memory before collate/transform
        self.pre_resize = pre_resize
    
    def _all_valid_frames(self, start_frame, end_frame, video_len, container, labels):
        imgs = []
        # Bound by both declared video_len and actual container length
        try:
            container_len = len(container)
        except Exception:
            container_len = video_len
        vid_end_frame = min(end_frame, video_len, container_len)
        # Guard against invalid range
        if start_frame >= vid_end_frame:
            frames_idx = []
        else:
            frames_idx = self.sample(start_frame, vid_end_frame, self.sample_rate)

        labels = self._labels_sample(labels, start_frame=start_frame, end_frame=vid_end_frame, samples_idx=frames_idx).copy()
        np_frames = _get_numpy_frames_by_index(container, frames_idx)
        if np_frames is not None and np_frames.shape[0] > 0:
            imgs.extend(_frames_to_pil_list(np_frames, channel_mode=self.channel_mode, pre_size=self.pre_resize))

        if len(imgs) < self.clip_seg_num:
            # Fallback padding frame
            if np_frames is not None and np_frames.shape[0] > 0:
                pad_frame = np_frames[-1].copy()
            else:
                pad_frame = np.zeros((240, 320, 3), dtype=np.uint8)
            pad_len = self.clip_seg_num - len(imgs)
            for i in range(pad_len):
                imgs.append(Image.fromarray(pad_frame, mode=self.channel_mode))

        # Build mask and pad/truncate labels/mask to fixed clip length
        vaild_mask = np.ones((labels.shape[0]))
        clip_len = self.clip_seg_num * self.sample_rate
        mask_pad_len = clip_len - labels.shape[0]
        if mask_pad_len > 0:
            void_mask = np.zeros((mask_pad_len))
            mask = np.concatenate([vaild_mask, void_mask], axis=0)
            labels = np.concatenate([labels, np.full((mask_pad_len), self.ignore_index)])
        else:
            mask = vaild_mask[:clip_len]
            labels = labels[:clip_len]

        return imgs, labels, mask
    
    def _some_valid_frames(self, start_frame, end_frame, video_len, frames_len, container, labels):
        imgs = []
        small_frames_video_len = min(frames_len, video_len)
        # IMPORTANT: bound frames_idx by available frames to avoid decord deadlock
        if start_frame < small_frames_video_len:
            frames_idx = self.sample(start_frame, small_frames_video_len, self.sample_rate)
        else:
            frames_idx = []
        label_frames_idx = self.sample(start_frame, small_frames_video_len, self.sample_rate)
        labels = self._labels_sample(labels, start_frame=start_frame, end_frame=small_frames_video_len, samples_idx=label_frames_idx).copy()
        np_frames = _get_numpy_frames_by_index(container, frames_idx)
        if np_frames is not None and getattr(np_frames, 'shape', [0])[0] > 0:
            imgs.extend(_frames_to_pil_list(np_frames, channel_mode=self.channel_mode, pre_size=self.pre_resize))
            pad_proto = np.zeros_like(np_frames[0])
        else:
            pad_proto = np.zeros((240, 320, 3), dtype=np.uint8)
        pad_len = self.clip_seg_num - len(imgs)
        for i in range(pad_len):
            imgs.append(Image.fromarray(pad_proto, mode=self.channel_mode))
        vaild_mask = np.ones((labels.shape[0]))
        mask_pad_len = self.clip_seg_num * self.sample_rate - labels.shape[0]
        void_mask = np.zeros((mask_pad_len))
        mask = np.concatenate([vaild_mask, void_mask], axis=0)
        labels = np.concatenate([labels, np.full((mask_pad_len), self.ignore_index)])

        return imgs, labels, mask
    
    def _labels_sample(self, labels, start_frame=0, end_frame=0, samples_idx=[]):
        if self.is_train:
            sample_labels = labels[samples_idx]
            sample_labels = np.repeat(sample_labels, repeats=self.sample_rate, axis=-1)
        else:
            sample_labels = labels[start_frame:end_frame]
        return sample_labels

    def __call__(self, results):
        """
        Args:
            frames_len: length of frames.
        return:
            sampling id.
        """
        frames_len = int(results['frames_len'])
        video_len = int(results['video_len'])
        results['frames_len'] = frames_len
        container = results['frames']
        labels = results['raw_labels']

        small_frames_video_len = min(frames_len, video_len)

        # generate sample index
        start_frame = results['sample_sliding_idx'] * self.sliding_window
        end_frame = start_frame + self.clip_seg_num * self.sample_rate
        # Cap end_frame by available frames to avoid over-fetch & memory blowup
        end_frame = min(end_frame, small_frames_video_len)
        if start_frame < small_frames_video_len and end_frame <= small_frames_video_len:
            imgs, labels, mask = self._all_valid_frames(start_frame, end_frame, video_len, container, labels)
        elif start_frame < small_frames_video_len and end_frame >= small_frames_video_len:
            imgs, labels, mask = self._some_valid_frames(start_frame, end_frame, video_len, frames_len, container, labels)
        else:
            imgs = []
            np_frames = np.zeros((240, 320, 3), dtype=np.uint8)
            pad_len = self.clip_seg_num
            for i in range(pad_len):
                imgs.append(Image.fromarray(np_frames, mode=self.channel_mode))
            mask = np.zeros((self.clip_seg_num * self.sample_rate))
            labels = np.full((self.clip_seg_num * self.sample_rate), self.ignore_index)

        # Ensure lengths are consistent (pad/truncate to fixed clip length)
        clip_len = self.clip_seg_num * self.sample_rate
        imgs = imgs[:self.clip_seg_num]
        # Pad labels/mask if shorter; truncate if longer
        if labels.shape[0] < clip_len:
            pad_len = clip_len - labels.shape[0]
            labels = np.concatenate([labels, np.full((pad_len,), self.ignore_index)])
            mask = np.concatenate([mask, np.zeros((pad_len,))])
        else:
            labels = labels[:clip_len]
            mask = mask[:clip_len]
        results['imgs'] = imgs.copy()
        results['labels'] = labels.copy()
        results['mask'] = mask.copy()
        return results

@SAMPLER.register()
class RGBFlowVideoStreamSampler():
    """
    Sample frames id.
    Returns:
        frames_idx: the index of sampled #frames.
    """

    def __init__(self,
                 is_train=False,
                 sample_rate=4,
                 clip_seg_num=15,
                 sliding_window=60,
                 ignore_index=-100,
                 channel_mode="RGB",
                 sample_mode='random'
                 ):
        self.sample_rate = sample_rate
        self.is_train = is_train
        self.clip_seg_num = clip_seg_num
        self.sliding_window = sliding_window
        self.ignore_index = ignore_index
        self.channel_mode = channel_mode
        self.sample = VideoFrameSample(mode = sample_mode)
    
    def _all_valid_frames(self, start_frame, end_frame, video_len, rgb_container, flow_container, labels):
        imgs = []
        flows = []
        vid_end_frame = end_frame
        if end_frame > video_len:
            vid_end_frame = video_len
        frames_idx = self.sample(start_frame, vid_end_frame, self.sample_rate)
        labels = self._labels_sample(labels, start_frame=start_frame, end_frame=end_frame, samples_idx=frames_idx).copy()
        rgb_frames_select = rgb_container.get_batch(frames_idx)
        flow_frames_select = flow_container.get_batch(frames_idx)
        # dearray_to_img
        np_frames = rgb_frames_select.asnumpy()
        for i in range(np_frames.shape[0]):
            imgbuf = np_frames[i].copy()
            imgs.append(Image.fromarray(imgbuf, mode=self.channel_mode))

        np_frames = flow_frames_select.asnumpy()
        for i in range(np_frames.shape[0]):
            imgbuf = np_frames[i].copy()
            flows.append(Image.fromarray(imgbuf, mode=self.channel_mode))

        if len(imgs) < self.clip_seg_num:
            np_frames = np_frames[-1].asnumpy().copy()
            pad_len = self.clip_seg_num - len(imgs)
            for i in range(pad_len):
                imgs.append(Image.fromarray(np_frames, mode=self.channel_mode))
    
        if len(flows) < self.clip_seg_num:
            np_frames = np_frames[-1].asnumpy().copy()
            pad_len = self.clip_seg_num - len(flows)
            for i in range(pad_len):
                flows.append(Image.fromarray(np_frames, mode=self.channel_mode))
                
        mask = np.ones((labels.shape[0]))
        return imgs, flows, labels, mask
    
    def _some_valid_frames(self, start_frame, end_frame, video_len, frames_len, rgb_container, flow_container, labels):
        imgs = []
        flows = []

        rgb_frames_idx = self.sample(start_frame, video_len, self.sample_rate)
        flow_frames_idx = self.sample(start_frame, video_len - 1, self.sample_rate)
        label_frames_idx = self.sample(start_frame, frames_len, self.sample_rate)
        labels = self._labels_sample(labels, start_frame=start_frame, end_frame=frames_len, samples_idx=label_frames_idx).copy()
        rgb_frames_select = rgb_container.get_batch(rgb_frames_idx)
        flow_frames_select = flow_container.get_batch(flow_frames_idx)
        # dearray_to_img
        np_frames = rgb_frames_select.asnumpy()
        for i in range(np_frames.shape[0]):
            imgbuf = np_frames[i].copy()
            imgs.append(Image.fromarray(imgbuf, mode=self.channel_mode))
        np_frames = np.zeros_like(np_frames[0])
        pad_len = self.clip_seg_num - len(imgs)
        for i in range(pad_len):
            imgs.append(Image.fromarray(np_frames, mode=self.channel_mode))
        
        np_frames = flow_frames_select.asnumpy()
        for i in range(np_frames.shape[0]):
            imgbuf = np_frames[i].copy()
            flows.append(Image.fromarray(imgbuf, mode=self.channel_mode))
        np_frames = np.zeros_like(np_frames[0])
        pad_len = self.clip_seg_num - len(flows)
        for i in range(pad_len):
            flows.append(Image.fromarray(np_frames, mode=self.channel_mode))
            
        vaild_mask = np.ones((labels.shape[0]))
        mask_pad_len = self.clip_seg_num * self.sample_rate - labels.shape[0]
        void_mask = np.zeros((mask_pad_len))
        mask = np.concatenate([vaild_mask, void_mask], axis=0)
        labels = np.concatenate([labels, np.full((mask_pad_len), self.ignore_index)])
        
        return imgs, flows, labels, mask
    
    def _labels_sample(self, labels, start_frame=0, end_frame=0, samples_idx=[]):
        if self.is_train:
            sample_labels = labels[samples_idx]
            sample_labels = np.repeat(sample_labels, repeats=self.sample_rate, axis=-1)
        else:
            sample_labels = labels[start_frame:end_frame]
        return sample_labels


    def __call__(self, results):
        """
        Args:
            frames_len: length of frames.
        return:
            sampling id.
        """
        frames_len = int(results['frames_len'])
        video_len = int(results['video_len'])
        results['frames_len'] = frames_len
        rgb_container = results['rgb_frames']
        flow_container = results['flow_frames']
        labels = results['raw_labels']

        # generate sample index
        start_frame = results['sample_sliding_idx'] * self.sliding_window
        end_frame = start_frame + self.clip_seg_num * self.sample_rate
        if start_frame < frames_len - 1 and end_frame < frames_len - 1:
            imgs, flows, labels, mask = self._all_valid_frames(start_frame, end_frame, video_len, rgb_container, flow_container, labels)
        elif start_frame < frames_len - 1 and end_frame >= frames_len - 1:
            imgs, flows, labels, mask = self._some_valid_frames(start_frame, end_frame, video_len, frames_len, rgb_container, flow_container, labels)
        else:
            imgs = []
            flows = []
            np_frames = np.zeros((224, 224, 3))
            pad_len = self.clip_seg_num
            for i in range(pad_len):
                imgs.append(Image.fromarray(np_frames, mode=self.channel_mode))
            for i in range(pad_len):
                flows.append(Image.fromarray(np_frames, mode=self.channel_mode))
            mask = np.zeros((self.clip_seg_num * self.sample_rate))
            labels = np.full((self.clip_seg_num * self.sample_rate), self.ignore_index)

        results['imgs'] = imgs[:self.clip_seg_num].copy()
        results['flows'] = flows[:self.clip_seg_num].copy()
        results['labels'] = labels.copy()
        results['mask'] = mask.copy()
        return results

@SAMPLER.register()
class VideoSampler():
    """
    Sample frames id.
    Returns:
        frames_idx: the index of sampled #frames.
    """

    def __init__(self,
                 is_train=False,
                 clip_seg_num=15,
                 ignore_index=-100,
                 channel_mode="RGB",
                 sample_mode='linspace'
                 ):
        self.is_train = is_train
        self.clip_seg_num = clip_seg_num
        self.ignore_index = ignore_index
        self.channel_mode = channel_mode
        self.sample = VideoFrameSample(mode = sample_mode)
        
    
    def _labels_sample(self, labels, start_frame=0, end_frame=0, samples_idx=[]):
        if self.is_train:
            sample_labels = labels[samples_idx]
        else:
            sample_labels = labels[start_frame:end_frame]
        return sample_labels

    def __call__(self, results):
        """
        Args:
            frames_len: length of frames.
        return:
            sampling id.
        """
        frames_len = int(results['frames_len'])
        video_len = int(results['video_len'])
        results['frames_len'] = frames_len
        container = results['frames']
        labels = results['raw_labels']

        # generate sample index
        imgs = []
        frames_idx = self.sample(0, video_len, self.clip_seg_num)
        labels = self._labels_sample(labels, start_frame=0, end_frame=frames_len, samples_idx=frames_idx).copy()
        frames_select = container.get_batch(frames_idx)
        # dearray_to_img
        np_frames = frames_select.asnumpy()
        for i in range(np_frames.shape[0]):
            imgbuf = np_frames[i].copy()
            imgs.append(Image.fromarray(imgbuf, mode=self.channel_mode))

        if len(imgs) < self.clip_seg_num:
            np_frames = np_frames[-1].asnumpy().copy()
            pad_len = self.clip_seg_num - len(imgs)
            for i in range(pad_len):
                imgs.append(Image.fromarray(np_frames, mode=self.channel_mode))
                
        mask = np.ones((labels.shape[0]))

        results['imgs'] = imgs[:self.clip_seg_num].copy()
        results['labels'] = labels.copy()
        results['masks'] = mask.copy()
        return results