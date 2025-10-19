'''
Author: Thyssen Wen
Date: 2022-03-21 11:12:50
LastEditors  : Thyssen Wen 
LastEditTime : 2025-08-27 13:20:00
Description: model postprecessing 
FilePath     : /ETESVS/model/post_precessings/stream_score_post_processing.py
'''
import numpy as np
import torch
import warnings
from ..builder import POSTPRECESSING

@POSTPRECESSING.register()
class StreamScorePostProcessing():
    """Online accumulation of per-frame class scores with fixed-cap buffers.

    Key properties vs. original:
      - **Fixed RAM cap** via `init_scores()` to avoid unbounded growth on long videos.
      - **Ignore-index masking** is honored end-to-end.
      - **Axis-safe argmax**: predictions are always computed per-frame (T), never per-class.
      - **Robustness checks**: guard out-of-range GT and predicted class ids.
    """
    def __init__(self,
                 num_classes,
                 clip_seg_num,
                 sliding_window,
                 sample_rate,
                 ignore_index=-100):
        self.clip_seg_num = clip_seg_num
        self.sliding_window = sliding_window
        self.sample_rate = sample_rate
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.init_flag = False
        self.epls = 1e-10
        self._cap_warned = False
        # Optional metadata for debugging invalid labels (set by runner on first clip)
        self._meta_vids = None
        self._meta_label_path = None
        self._meta_video_length = None

    # ------------------------------
    # Buffer init
    # ------------------------------
    def init_scores(self, sliding_num, batch_size):
        """Pre-allocate fixed-size buffers for online accumulation.

        Buffer temporal length grows with (sliding_num * sliding_window + clip_len),
        but is **capped** to avoid unbounded memory for very long videos.
        """
        clip_len = int(self.clip_seg_num * self.sample_rate)
        max_temporal_len = int(sliding_num * self.sliding_window + clip_len)

        # Safety cap (frames). Tune if your machine has more/less RAM.
        cap = 50000

        # Round up to multiple of clip_len for cleaner writes
        if max_temporal_len % clip_len != 0:
            padded_len = max_temporal_len + (clip_len - max_temporal_len % clip_len)
        else:
            padded_len = max_temporal_len

        sample_videos_max_len = min(padded_len, cap)

        # Also align to `sliding_window` for simpler index math
        rem = sample_videos_max_len % self.sliding_window
        if rem != 0:
            sample_videos_max_len += (self.sliding_window - rem)

        self.sample_videos_max_len = int(sample_videos_max_len)

        # Pre-allocate buffers
        self.pred_scores = np.zeros((batch_size, self.num_classes, self.sample_videos_max_len), dtype=np.float32)
        self.video_gt = np.full((batch_size, self.sample_videos_max_len), self.ignore_index, dtype=np.int16)
        self.init_flag = True

    # ------------------------------
    # Online write/update
    # ------------------------------
    def update(self, seg_scores, gt, idx):
        """
        Write one sliding window block into the ring buffer.

        Args:
            seg_scores: Tensor [stage_num, N, C, T]
            gt        : Tensor [N, T]
            idx       : int, sliding window index (0-based)
        Returns:
            float: mini-batch accuracy on the written block (ignoring `ignore_index`).
        """
        with torch.no_grad():
            if not self.init_flag:
                raise RuntimeError("[StreamScorePostProcessing] Call init_scores() before update().")

            # compute target frame range in the global timeline
            start_frame = max(int(idx) * self.sliding_window, 0)
            end_frame = start_frame + int(self.clip_seg_num * self.sample_rate)

            # clip to buffer upper bound
            if end_frame > self.sample_videos_max_len:
                if not self._cap_warned:
                    warnings.warn(
                        f"[StreamScorePostProcessing] Buffer reached cap ({self.sample_videos_max_len} frames). "
                        "Later frames will be dropped. Consider increasing cap or reducing sliding_window/video length.")
                    self._cap_warned = True
                end_frame = self.sample_videos_max_len

            block_len = end_frame - start_frame
            if block_len <= 0:
                return 0.0  # nothing written

            # move to cpu numpy
            seg_np = seg_scores[-1, :].detach().cpu().numpy()  # [N, C, T]
            gt_np = gt.detach().cpu().numpy()                  # [N, T]

            # truncate network T if longer than block_len
            seg_block = seg_np[:, :, :block_len]
            gt_block = gt_np[:, :block_len]

            # guard GT range
            invalid = (gt_block < 0) | (gt_block >= self.num_classes)
            if np.any(invalid):
                # Emit a detailed warning: show sample positions and map to txt line if possible
                try:
                    bad_positions = np.where(invalid)  # tuple (N_idx, T_idx)
                    sample_show = min(10, bad_positions[0].size)
                    examples = []
                    n_ignored = int(np.sum(gt_block == self.ignore_index))
                    n_over = int(np.sum(gt_block >= self.num_classes))
                    for k in range(sample_show):
                        bi = int(bad_positions[0][k])
                        ti = int(bad_positions[1][k])
                        global_t = int(start_frame + ti)
                        vname = None
                        lpath = None
                        vlen = None
                        line_no = None
                        try:
                            if isinstance(self._meta_vids, list) and bi < len(self._meta_vids):
                                vname = self._meta_vids[bi]
                            if isinstance(self._meta_label_path, list) and bi < len(self._meta_label_path):
                                lpath = self._meta_label_path[bi]
                            if isinstance(self._meta_video_length, (list, np.ndarray)) and bi < len(self._meta_video_length):
                                vlen = int(self._meta_video_length[bi])
                            # Map to txt line (1-based) if within video length; otherwise mark as padding
                            if vlen is not None and global_t < vlen:
                                line_no = global_t + 1
                            elif vlen is not None:
                                line_no = f"padding(>{vlen})"
                        except Exception:
                            pass
                        examples.append(dict(batch=bi, global_t=global_t, vid=vname, label_txt=lpath, line=line_no))
                    warnings.warn(
                        f"[StreamScorePostProcessing] Out-of-range GT in update(): min={gt_block.min()}, max={gt_block.max()}, "
                        f"num_bad={int(invalid.sum())}, ignore_count={n_ignored}, overK_count={n_over}. "
                        f"examples={examples}. These will be set to ignore_index={self.ignore_index}.")
                except Exception:
                    pass
                gt_block = gt_block.copy()
                gt_block[invalid] = self.ignore_index

            # write into buffers
            self.pred_scores[:, :, start_frame:end_frame] = seg_block
            self.video_gt[:, start_frame:end_frame] = gt_block

            # compute mini-batch accuracy only on valid labels within the block
            pred_block = np.argmax(seg_block, axis=1)  # [N, T]
            valid_mask = (gt_block != self.ignore_index)
            valid_cnt = np.sum(valid_mask, axis=1)
            hit_cnt = np.sum((pred_block == gt_block) & valid_mask, axis=1)
            acc = np.mean(hit_cnt / (valid_cnt + self.epls))
        return float(acc)

    # ------------------------------
    # Finalize output for metric
    # ------------------------------
    def output(self):
        """Return lists for metric computation, masking out ignore_index.

        Produces per-sample:
          - pred_score_list: [C, T_valid]
          - pred_cls_list  : [T_valid]
          - ground_truth_list: [T_valid]
        where T_valid indexes only frames whose gt != ignore_index.
        """
        if not self.init_flag:
            raise RuntimeError("[StreamScorePostProcessing] Call init_scores() before output().")

        pred_score_list = []
        pred_cls_list = []
        ground_truth_list = []

        B = self.pred_scores.shape[0]
        K = self.num_classes
        for bs in range(B):
            # valid positions: not ignore_index AND within class range
            mask = (self.video_gt[bs, :] != self.ignore_index)
            mask &= (self.video_gt[bs, :] >= 0) & (self.video_gt[bs, :] < K)
            if not np.any(mask):
                pred_cls_list.append(np.array([], dtype=np.int64))
                pred_score_list.append(np.zeros((K, 0), dtype=np.float32))
                ground_truth_list.append(np.array([], dtype=np.int64))
                continue

            idx = np.nonzero(mask)[0]
            # Safe gather along temporal axis; avoid NumPy advanced-indexing axis reordering
            scores_ct = np.take(self.pred_scores[bs], idx, axis=-1)  # (C, T_valid)
            # Normalize shape in case any reordering happened (defensive)
            if scores_ct.ndim == 2 and scores_ct.shape[0] != K and scores_ct.shape[1] == K:
                scores_ct = scores_ct.T  # ensure (C, T_valid)
            # Final guard
            if scores_ct.shape[0] != K:
                raise RuntimeError(f"[StreamScorePostProcessing] scores_ct shape unexpected: {scores_ct.shape}, expected (C,T) with C={K}")

            gt_valid = self.video_gt[bs, idx].astype(np.int64, copy=False)  # (T_valid,)

            # per-frame argmax over class dim
            predicted = np.argmax(scores_ct, axis=0).astype(np.int64)       # (T_valid,)

            # hard-guard for future regressions
            if predicted.size and (predicted.max() >= K or predicted.min() < 0):
                raise RuntimeError(
                    f"[StreamScorePostProcessing] Predicted class id out of range: "
                    f"min={predicted.min()}, max={predicted.max()}, K={K}. "
                    f"This implies wrong score layout (C,T) vs (T,C) or argmax axis.")

            # optional lightweight debug
            try:
                print(f"[POSTPROC] bs={bs} T_valid={predicted.size} pred_min={predicted.min() if predicted.size else 'NA'} pred_max={predicted.max() if predicted.size else 'NA'} K={K}")
            except Exception:
                pass

            pred_cls_list.append(predicted)
            pred_score_list.append(scores_ct.astype(np.float32, copy=False))
            ground_truth_list.append(gt_valid)

        return pred_score_list, pred_cls_list, ground_truth_list