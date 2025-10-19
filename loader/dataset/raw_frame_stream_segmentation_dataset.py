'''
Author: Thyssen Wen
Date: 2022-03-21 11:12:50
LastEditors  : Thyssen Wen
LastEditTime : 2022-05-26 22:38:31
Description: dataset class
FilePath     : /ETESVS/loader/dataset/raw_frame_stream_segmentation_dataset.py
'''
import os.path as osp
import numpy as np
import os
import copy
import torch
import torch.utils.data as data
from ..builder import DATASET
from utils.logger import get_logger

@DATASET.register()
class RawFrameStreamSegmentationDataset(data.IterableDataset):
    """Video dataset for action recognition
       The dataset loads raw videos and apply specified transforms on them.
       The index file is a file with multiple lines, and each line indicates
       a sample video with the filepath and label, which are split with a whitesapce.
       Example of a inde file:
        file tree:
        ─── gtea
            ├── Videos
            │   ├── S1_Cheese_C1.mp4
            │   ├── S1_Coffee_C1.mp4
            │   ├── S1_CofHoney_C1.mp4
            │   └── ...
            ├── groundTruth
            │   ├── S1_Cheese_C1.txt
            │   ├── S1_Coffee_C1.txt
            │   ├── S1_CofHoney_C1.txt
            │   └── ...
            ├── splits
            │   ├── test.split1.bundle
            │   ├── test.split2.bundle
            │   ├── test.split3.bundle
            │   └── ...
            └── mapping.txt
       Args:
           file_path(str): Path to the index file.
           pipeline(XXX): A sequence of data transforms.
           **kwargs: Keyword arguments for ```BaseDataset```.
    """
    def __init__(self,
                 file_path,
                 videos_path,
                 gt_path,
                 pipeline,
                 actions_map_file_path,
                 temporal_clip_batch_size,
                 video_batch_size,
                 sliding_window=60,
                 clip_seg_num=15,
                 sample_rate=4,
                 suffix='',
                 dataset_type='gtea',
                 data_prefix=None,
                 train_mode=True,
                 drap_last=False,
                 local_rank=-1,
                 nprocs=1,
                 lazy_labels=False,
                 trim_to_label=False):
        super().__init__()
        self.logger = get_logger("SVTAS")
        self.suffix = suffix
        self.videos_path = videos_path
        self.gt_path = gt_path
        self.actions_map_file_path = actions_map_file_path
        self.dataset_type = dataset_type
        self.sliding_window = sliding_window
        self.clip_seg_num = clip_seg_num
        self.sample_rate = sample_rate
        self.lazy_labels = lazy_labels
        # If True, hard-clip decoded frames/time steps to label length
        self.trim_to_label = trim_to_label

        self.file_path = file_path
        self.data_prefix = osp.realpath(data_prefix) if \
            data_prefix is not None and osp.isdir(data_prefix) else data_prefix
        self.pipeline = pipeline
        # Cache per-video labels to avoid re-reading text files for every window
        # key: video_name, value: np.ndarray of class ids (int64)
        self._labels_cache = {}

        # distribute
        self.local_rank = local_rank
        self.nprocs = nprocs
        self.drap_last = drap_last
        if self.nprocs > 1:
            self.drap_last = True
        self.video_batch_size = video_batch_size

        # actions dict generate
        with open(self.actions_map_file_path, 'r') as file_ptr:
            actions = [ln.strip() for ln in file_ptr.read().split('\n') if ln.strip()]
        self.actions_dict = {a.split()[1]: int(a.split()[0]) for a in actions}
        # Debug print mapping content once
        if os.getenv('SVTAS_DEBUG', '0') != '0':
            try:
                id2label = {v: k for k, v in self.actions_dict.items()}
                ordered = [id2label[i] for i in sorted(id2label.keys())]
                self.logger.info(f"[MAPPING] Loaded mapping from {self.actions_map_file_path}: num_classes={len(id2label)} order_by_id={ordered}")
            except Exception as e:
                self.logger.info(f"[MAPPING] Print mapping failed: {e}")

        # Sampler list must use *the same filtering rules* as load_file()
        self.video_sampler_dataloader = torch.utils.data.DataLoader(
            VideoSamplerDataset(
                file_path=file_path,
                filter_suffix="_argumented",
                videos_path=self.videos_path,
                dataset_type=self.dataset_type
            ),
            batch_size=video_batch_size,
            num_workers=0,
            shuffle=train_mode
        )
        if train_mode is False:
            self._viodeo_sample_shuffle()

        # iterable
        self.temporal_clip_batch_size = temporal_clip_batch_size

    def _viodeo_sample_shuffle(self):
        # sampler video order
        self.info_list = self._stream_order_sample(self.video_sampler_dataloader)

    def _stream_order_sample(self, video_sampler_dataloader):
        sample_videos_list = []
        self.step_num = len(video_sampler_dataloader)
        for step, sample_videos in enumerate(video_sampler_dataloader):
            if self.drap_last is True and len(list(sample_videos)) < self.video_batch_size:
                break
            sample_videos_list.append([step, list(sample_videos)])
        info_list = self.load_file(sample_videos_list).copy()
        return info_list

    def parse_file_paths(self, input_path):
        """Read bundle file and apply dataset-specific filtering.

        - Skip empty lines
        - Skip entries that end with '_argumented'
        - For 'surgery' dataset: keep only those that can be resolved to an existing video file
        """
        with open(input_path, 'r') as file_ptr:
            raw_info = [ln.strip() for ln in file_ptr.read().split('\n') if ln.strip()]

        # 1) drop *_argumented
        info = [x for x in raw_info if not x.endswith('_argumented')]

        if self.dataset_type in ['gtea', '50salads', 'thumos14', 'egtea']:
            # no additional mapping/structure, keep the filtered list
            if os.getenv('SVTAS_DEBUG', '0') != '0':
                try:
                    self.logger.info(f"[BUNDLE] {input_path}: lines={len(raw_info)} after_filter={len(info)} first50={info[:50]}")
                except Exception:
                    pass
            return info
        elif self.dataset_type in ['surgery']:
            # verify existence under {videos_path}/{id}/{id}.{ext}
            filtered = []
            candidate_exts = ['.mp4', '.MP4', '.avi', '.AVI', '.mkv', '.MKV']
            not_found = []
            for name in info:
                vid = name.split('.')[0]
                video_path = None
                for ext in candidate_exts:
                    cand = os.path.join(self.videos_path, vid, vid + ext)
                    if osp.isfile(cand):
                        video_path = cand
                        break
                if video_path is None:
                    # fallback: any video file inside the subfolder
                    folder_dir = os.path.join(self.videos_path, vid)
                    if osp.isdir(folder_dir):
                        for fn in os.listdir(folder_dir):
                            if fn.lower().endswith(('.mp4', '.avi', '.mkv')):
                                video_path = os.path.join(folder_dir, fn)
                                break
                if video_path is not None:
                    filtered.append(vid)
                else:
                    not_found.append(vid)
            if os.getenv('SVTAS_DEBUG', '0') != '0':
                try:
                    self.logger.info(f"[BUNDLE] {input_path}: lines={len(raw_info)} after_filter={len(info)} resolved={len(filtered)} missing={len(not_found)}")
                    if filtered:
                        self.logger.info(f"[BUNDLE] resolved vids (first50): {filtered[:50]}")
                    if not_found:
                        self.logger.warning(f"[BUNDLE] missing vids (first50): {not_found[:50]}")
                except Exception:
                    pass
            return filtered
        elif self.dataset_type in ['breakfast']:
            refine_info = []
            for info_name in info:
                video_ptr = info_name.split('.')[0].split('_')
                file_name = ''
                for j in range(2):
                    if video_ptr[j] == 'stereo01':
                        video_ptr[j] = 'stereo'
                    file_name = file_name + video_ptr[j] + '/'
                file_name = file_name + video_ptr[2] + '_' + video_ptr[3]
                if 'stereo' in file_name:
                    file_name = file_name + '_ch0'
                refine_info.append([info_name, file_name])
            return refine_info
        else:
            return info

    def load_file(self, sample_videos_list):
        """Load index file to get video information."""
        video_segment_lists = self.parse_file_paths(self.file_path)
        if os.getenv('SVTAS_DEBUG', '0') != '0':
            try:
                self.logger.info(f"[DATASET] Using {len(video_segment_lists)} videos from bundle: {self.file_path}")
            except Exception:
                pass
        info_list = [[] for i in range(self.nprocs)]
        # sample step
        for step, sample_idx_list in sample_videos_list:
            # sample step clip
            video_sample_segment_lists = [[] for i in range(self.nprocs)]
            for sample_idx_list_idx in range(len(sample_idx_list)):
                nproces_idx = sample_idx_list_idx % self.nprocs
                sample_idx = sample_idx_list[sample_idx_list_idx]
                video_sample_segment_lists[nproces_idx].append(video_segment_lists[sample_idx])

            max_len = 0
            info_proc = [[] for i in range(self.nprocs)]
            for proces_idx in range(self.nprocs):
                # convert sample
                info = []
                for video_segment in video_sample_segment_lists[proces_idx]:
                    if self.dataset_type in ['gtea', '50salads', 'thumos14', 'egtea']:
                        video_name = video_segment.split('.')[0]
                        label_path = os.path.join(self.gt_path, video_name + '.txt')

                        video_path = os.path.join(self.videos_path, video_name + '.mp4')
                        if not osp.isfile(video_path):
                            video_path = os.path.join(self.videos_path, video_name + '.avi')
                            if not osp.isfile(video_path):
                                raise NotImplementedError
                    elif self.dataset_type in ['surgery']:
                        # For "surgery" dataset:
                        # - Each line in the index file is a video id / folder name (e.g., "6")
                        # - Video is at: {videos_path}/{video_id}/{video_id}.mp4
                        # - Label is at: {gt_path}/{video_id}.txt
                        video_name = video_segment.strip().split('.')[0]
                        label_path = os.path.join(self.gt_path, video_name + '.txt')

                        # Try common extensions and case variants inside the subfolder named after the video id
                        candidate_exts = ['.mp4', '.MP4', '.avi', '.AVI', '.mkv', '.MKV']
                        video_path = None
                        for ext in candidate_exts:
                            cand = os.path.join(self.videos_path, video_name, video_name + ext)
                            if osp.isfile(cand):
                                video_path = cand
                                break
                        if video_path is None:
                            # As a fallback, also accept any single video file inside the subfolder
                            folder_dir = os.path.join(self.videos_path, video_name)
                            if osp.isdir(folder_dir):
                                for fn in os.listdir(folder_dir):
                                    if fn.lower().endswith(('.mp4', '.avi', '.mkv')):
                                        video_path = os.path.join(folder_dir, fn)
                                        break
                        if video_path is None:
                            raise NotImplementedError(f'Video file not found for {video_name} under {os.path.join(self.videos_path, video_name)}')
                    elif self.dataset_type in ['breakfast']:
                        video_segment_name, video_segment_path = video_segment
                        video_name = video_segment_name.split('.')[0]
                        label_path = os.path.join(self.gt_path, video_name + '.txt')

                        video_path = os.path.join(self.videos_path, video_segment_path + '.mp4')
                        if not osp.isfile(video_path):
                            video_path = os.path.join(self.videos_path, video_segment_path + '.avi')
                            if not osp.isfile(video_path):
                                raise NotImplementedError

                    # Read labels once per video and cache
                    file_ptr = open(label_path, 'r')
                    content = [ln.strip() for ln in file_ptr.read().split('\n') if ln.strip()]
                    file_ptr.close()
                    video_length = len(content)

                    # Build or reuse label cache
                    classes = self._labels_cache.get(video_name)
                    if classes is None:
                        classes = np.fromiter((self.actions_dict[x] for x in content), dtype='int64', count=video_length)
                        # Debug: strict range check on raw labels (before any padding)
                        try:
                            K = int(len(self.actions_dict))
                            bad_idx = np.where((classes < 0) | (classes >= K))[0]
                            if bad_idx.size > 0:
                                # Report first few offending lines (1-based line numbers)
                                examples = [(int(i)+1, int(classes[int(i)])) for i in bad_idx[:10]]
                                self.logger.warning(f"[GT-FILE] Out-of-range labels in {label_path}: K={K}, examples(line,value)={examples} total_bad={int(bad_idx.size)}")
                        except Exception:
                            pass
                        self._labels_cache[video_name] = classes

                    if max_len < video_length:
                        max_len = video_length
                    precise_sliding_num = video_length // self.sliding_window
                    if video_length % self.sliding_window != 0:
                        precise_sliding_num = precise_sliding_num + 1

                    # Keep info small; don't embed full labels to avoid duplication
                    info.append(
                        dict(filename=video_path,
                             label_path=label_path,
                             video_name=video_name,
                             video_length=video_length,
                             precise_sliding_num=precise_sliding_num))
                info_proc[proces_idx] = info

            # construct sliding num
            sliding_num = max_len // self.sliding_window
            if max_len % self.sliding_window != 0:
                sliding_num = sliding_num + 1

            # nprocs sync
            for proces_idx in range(self.nprocs):
                info_list[proces_idx].append([step, sliding_num, info_proc[proces_idx]])
        return info_list

    def _get_one_videos_clip(self, idx, info):
        imgs_list = []
        labels_list = []
        masks_list = []
        vid_list = []
        label_path_list = []
        video_length_list = []
        precise_sliding_num_list = []
        
        for single_info in info:
            sample_segment = single_info.copy()
            sample_segment['sample_sliding_idx'] = idx
            # Provide the full-length labels (from cache) so that sampler/decoder
            # can compute lengths correctly, and they will slice per-window.
            vid = single_info['video_name']
            labels_arr = self._labels_cache.get(vid)
            if labels_arr is None:
                raise RuntimeError(f"Labels cache miss for video {vid}")
            sample_segment['raw_labels'] = labels_arr

            sample_segment = self.pipeline(sample_segment)
            # Normalize lengths to fixed window to avoid concat mismatches
            clip_len = int(self.clip_seg_num * self.sample_rate)
            lbl = np.asarray(sample_segment['labels'])
            msk = np.asarray(sample_segment['mask'], dtype=np.float32)
            # Optional hard-clip by label length: ensure we never pass frames beyond available labels
            if self.trim_to_label:
                # raw_labels are full GT sequence at label-rate (one per time step); align to sample_rate
                raw_lbl = np.asarray(sample_segment.get('raw_labels'))
                if raw_lbl is not None and raw_lbl.size > 0:
                    # Effective max steps limited by raw label length
                    max_steps = int(raw_lbl.shape[0])
                    # Current window is clip_len frames -> clip_seg_num steps
                    # msk/lbl are per-frame arrays sized clip_len; convert max_steps to frame domain
                    max_frames = int(max_steps * self.sample_rate)
                    if lbl.shape[0] > max_frames:
                        lbl = lbl[:max_frames]
                        msk = msk[:max_frames]
            if lbl.shape[0] < clip_len:
                pad = clip_len - lbl.shape[0]
                lbl = np.concatenate([lbl, np.full((pad,), -100, dtype=lbl.dtype)])
                msk = np.concatenate([msk, np.zeros((pad,), dtype=np.float32)])
            elif lbl.shape[0] > clip_len:
                lbl = lbl[:clip_len]
                msk = msk[:clip_len]
            # imgs: tensor labels: ndarray mask: ndarray vid_list : str list
            imgs_list.append(sample_segment['imgs'].unsqueeze(0))
            labels_list.append(np.expand_dims(lbl, axis=0))
            masks_list.append(np.expand_dims(msk, axis=0))
            vid_list.append(sample_segment['video_name'])
            # Keep meta for debugging
            if 'label_path' in single_info:
                label_path_list.append(single_info['label_path'])
            else:
                label_path_list.append(None)
            if 'video_length' in single_info:
                video_length_list.append(int(single_info['video_length']))
            else:
                video_length_list.append(None)
            precise_sliding_num_list.append(np.expand_dims(sample_segment['precise_sliding_num'], axis=0))

        imgs = torch.concat(imgs_list, dim=0)
        labels = np.concatenate(labels_list, axis=0).astype(np.int64)
        masks = np.concatenate(masks_list, axis=0).astype(np.float32)
        precise_sliding_num = np.concatenate(precise_sliding_num_list, axis=0).astype(np.float32)

        # compose result
        data_dict = {}
        data_dict['imgs'] = imgs
        data_dict['labels'] = labels
        data_dict['masks'] = masks
        data_dict['precise_sliding_num'] = precise_sliding_num
        data_dict['vid_list'] = vid_list
        data_dict['label_path_list'] = label_path_list
        data_dict['video_length_list'] = video_length_list

        if os.getenv('SVTAS_DATASET_MEMDEBUG', '0') != '0' and idx == 0:
            try:
                import resource
                rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                rss_gb = rss_kb / (1024 ** 2) if rss_kb else 0.0
                first_vid = vid_list[0] if vid_list else 'NA'
                self.logger.info(f"[DATA-WORKER-MEM] vid={first_vid} rss~{rss_gb:.2f}GB clip_frames={self.clip_seg_num * self.sample_rate} cached_labels={labels.shape[-1]}")
            except Exception:
                pass
        return data_dict
    
    def _get_end_videos_clip(self):
        # compose result
        data_dict = {}
        data_dict['imgs'] = 0
        data_dict['labels'] = 0
        data_dict['masks'] = 0
        data_dict['vid_list'] = []
        data_dict['sliding_num'] = 0
        data_dict['precise_sliding_num'] = 0
        data_dict['step'] = self.step_num
        data_dict['current_sliding_cnt'] = -1
        return data_dict
    
    def _genrate_sampler(self, woker_id, num_workers):
        if self.local_rank < 0:
            # single gpu train
            return self._step_sliding_sampler(woker_id=woker_id, num_workers=num_workers, info_list=self.info_list[0])
        else:
            # multi gpu train
            sample_info_list = self.info_list[self.local_rank]
            return self._step_sliding_sampler(woker_id=woker_id, num_workers=num_workers, info_list=sample_info_list)
    
    def _step_sliding_sampler(self, woker_id, num_workers, info_list):
        # dispatch function
        current_sliding_cnt = woker_id * self.temporal_clip_batch_size
        mini_sliding_cnt = 0
        next_step_flag = False
        for step, sliding_num, info in info_list:
            while current_sliding_cnt < sliding_num and len(info) > 0:
                while mini_sliding_cnt < self.temporal_clip_batch_size:
                    if current_sliding_cnt < sliding_num:
                        data_dict = self._get_one_videos_clip(current_sliding_cnt, info)
                        data_dict['sliding_num'] = sliding_num
                        data_dict['step'] = step
                        data_dict['current_sliding_cnt'] = current_sliding_cnt
                        yield data_dict
                        current_sliding_cnt = current_sliding_cnt + 1
                        mini_sliding_cnt = mini_sliding_cnt + 1
                    else:
                        next_step_flag = True
                        break
                if current_sliding_cnt <= sliding_num and next_step_flag == False:
                    current_sliding_cnt = current_sliding_cnt + (num_workers - 1) * self.temporal_clip_batch_size

                if mini_sliding_cnt >= self.temporal_clip_batch_size:
                    mini_sliding_cnt = 0

            # modify num_worker
            current_sliding_cnt = current_sliding_cnt - sliding_num
            next_step_flag = False
        yield self._get_end_videos_clip()

    def __len__(self):
        """Return an estimate of total samples yielded by this IterableDataset.

        For IterableDataset, __len__ is optional. If provided, DataLoader uses it to
        estimate the number of batches as ceil(len(dataset)/batch_size).

        Our iterator yields one sample per sliding window index across steps.
        Therefore, a better approximation than `step_num` is the sum of
        `sliding_num` over all steps for this rank. We add +1 for the final
        end-of-stream marker per epoch.
        """
        try:
            # Select this-rank's info list
            if hasattr(self, 'info_list') and isinstance(self.info_list, list) and len(self.info_list) > 0:
                info_for_rank = self.info_list[self.local_rank] if self.local_rank >= 0 else self.info_list[0]
                total = 0
                for tpl in info_for_rank:
                    # each tpl is [step, sliding_num, info_proc]
                    if isinstance(tpl, (list, tuple)) and len(tpl) >= 2:
                        total += int(tpl[1])
                # ensure not smaller than step_num; add 1 for end marker
                return max(total + 1, int(getattr(self, 'step_num', 0) or 0))
        except Exception:
            pass
        # fallback: number of video-batch steps
        return int(getattr(self, 'step_num', 0) or 0)
    
    def __iter__(self):
        """ Get the sample for either training or testing given index"""
        worker_info = torch.utils.data.get_worker_info()
        # single worker
        if worker_info is None:
            sample_iterator = self._genrate_sampler(0, 1)
        else: # multiple workers
            woker_id = worker_info.id
            num_workers = int(worker_info.num_workers)
            sample_iterator = self._genrate_sampler(woker_id, num_workers)
        return sample_iterator

class VideoSamplerDataset(data.Dataset):
    def __init__(self,
                 file_path,
                 filter_suffix="_argumented",
                 videos_path=None,
                 dataset_type=None):
        super().__init__()
        self.file_path = file_path
        self.filter_suffix = filter_suffix
        self.videos_path = videos_path
        self.dataset_type = dataset_type
        self.info = self.load_file()

    def parse_file_paths(self, input_path):
        with open(input_path, 'r') as file_ptr:
            raw_info = [ln.strip() for ln in file_ptr.read().split('\n') if ln.strip()]
        # drop *_argumented
        info = [x for x in raw_info if not (self.filter_suffix and x.endswith(self.filter_suffix))]
        # Optional existence check for surgery layout
        if self.dataset_type == 'surgery' and self.videos_path is not None:
            filtered = []
            candidate_exts = ['.mp4', '.MP4', '.avi', '.AVI', '.mkv', '.MKV']
            for name in info:
                vid = name.split('.')[0]
                video_path = None
                for ext in candidate_exts:
                    cand = os.path.join(self.videos_path, vid, vid + ext)
                    if osp.isfile(cand):
                        video_path = cand
                        break
                if video_path is None:
                    folder_dir = os.path.join(self.videos_path, vid)
                    if osp.isdir(folder_dir):
                        for fn in os.listdir(folder_dir):
                            if fn.lower().endswith(('.mp4', '.avi', '.mkv')):
                                video_path = os.path.join(folder_dir, fn)
                                break
                if video_path is not None:
                    filtered.append(vid)
            return filtered
        return info

    def load_file(self):
        """Load index file to get video information."""
        video_segment_lists = self.parse_file_paths(self.file_path)
        return video_segment_lists
    
    def __len__(self):
        """get the size of the dataset."""
        return len(self.info)

    def __getitem__(self, idx):
        """ Get the sample for either training or testing given index"""
        return idx