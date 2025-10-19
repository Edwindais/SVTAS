'''
Author       : Thyssen Wen
Date         : 2022-05-18 15:11:13
LastEditors  : Thyssen Wen
LastEditTime : 2022-07-16 10:01:05
Description  : Temporal action segmentation base class
FilePath     : /ETESVS/metric/temporal_action_segmentation/temporal_action_segmentation_base_class.py
'''
import os
import numpy as np
import pandas as pd
from ..base_metric import BaseMetric
from utils.config import get_logger
from ..builder import METRIC

from .temporal_action_segmentation_metric_utils import get_labels_scores_start_end_time, get_labels_start_end_time
from .temporal_action_segmentation_metric_utils import levenstein, edit_score, f_score, boundary_AR
from .temporal_action_segmentation_metric_utils import wrapper_compute_average_precision

@METRIC.register()
class BaseTASegmentationMetric(BaseMetric):
    """
    Test for Video Segmentation based model.
    """

    def __init__(self,
                 overlap,
                 actions_map_file_path,
                 train_mode=False,
                 max_proposal=100,
                 tiou_thresholds=np.linspace(0.5, 0.95, 10),
                 file_output=False,
                 score_output=False,
                 output_dir="output/results/pred_gt_list/",
                 score_output_dir="output/results/analysis/"):
        """prepare for metrics
        """
        super().__init__()
        self.logger = get_logger("SVTAS")
        self.elps = 1e-10
        self.file_output = file_output
        self.score_output = score_output
        self.output_dir = output_dir
        self.score_output_dir = score_output_dir
        self.train_mode = train_mode

        if self.file_output is True and self.train_mode is False:
            isExists = os.path.exists(self.output_dir)
            if not isExists:
                os.makedirs(self.output_dir)

        if self.score_output is True and self.train_mode is False:
            isExists = os.path.exists(self.score_output_dir)
            if not isExists:
                os.makedirs(self.score_output_dir)

        # actions dict generate
        # Robust mapping parsing: include all non-empty lines (avoid dropping the last line when no trailing newline)
        with open(actions_map_file_path, 'r') as file_ptr:
            actions = [ln.strip() for ln in file_ptr.read().split('\n') if ln.strip()]
        self.actions_dict = {}
        for a in actions:
            self.actions_dict[a.split()[1]] = int(a.split()[0])
        # Debug: log mapping content and order
        if os.getenv('SVTAS_DEBUG', '0') != '0':
            try:
                id2label = {v: k for k, v in self.actions_dict.items()}
                ordered = [id2label[i] for i in sorted(id2label.keys())]
                self.logger.info(f"[MAPPING] Metric mapping from {actions_map_file_path}: num_classes={len(id2label)} order_by_id={ordered}")
            except Exception as e:
                self.logger.info(f"[MAPPING] Metric mapping print failed: {e}")

        # cls score
        self.overlap = overlap
        self.overlap_len = len(overlap)

        self.cls_tp = np.zeros(self.overlap_len)
        self.cls_fp = np.zeros(self.overlap_len)
        self.cls_fn = np.zeros(self.overlap_len)
        self.total_correct = 0
        self.total_edit = 0
        self.total_frame = 0
        self.total_video = 0

        # boundary score
        self.max_proposal = max_proposal
        self.AR_at_AN = [[] for _ in range(max_proposal)]

        # localization score
        self.tiou_thresholds = tiou_thresholds
        self.pred_results_dict = {
            "video-id": [],
            "t_start": [],
            "t_end": [],
            "label": [],
            "score": []
        }
        self.gt_results_dict = {
            "video-id": [],
            "t_start": [],
            "t_end": [],
            "label": []
        }

    @staticmethod
    def _expand_vid_to_length(vid, target_len):
        """Ensure the video id container matches the expected target length."""
        if target_len <= 0:
            return []

        # Convert numpy array to a python object we can reason about
        if isinstance(vid, np.ndarray):
            vid = vid.tolist()

        # Handle list/tuple inputs where length might be mismatched
        if isinstance(vid, (list, tuple)):
            vid_list = list(vid)
            if len(vid_list) == target_len:
                return vid_list
            if len(vid_list) == 1:
                return vid_list * target_len
            # Repeat cyclically to satisfy the requested length while preserving order
            repeat = (target_len + len(vid_list) - 1) // len(vid_list)
            expanded = vid_list * repeat
            return expanded[:target_len]

        # Treat everything else (including str, int) as a scalar id
        return [vid] * target_len

    @staticmethod
    def _ensure_list(data):
        if data is None:
            return []
        if isinstance(data, list):
            return data
        if isinstance(data, tuple):
            return list(data)
        if isinstance(data, np.ndarray):
            return data.tolist()
        try:
            return list(data)
        except Exception:
            return [data]

    @staticmethod
    def _resolve_vid_identifier(batch_vid, index=0):
        """Return a string identifier for the given batch video entry."""
        candidate = batch_vid
        try:
            if isinstance(batch_vid, (list, tuple, np.ndarray)) and len(batch_vid) > 0:
                if index < len(batch_vid):
                    candidate = batch_vid[index]
                else:
                    candidate = batch_vid[-1]
        except Exception:
            candidate = batch_vid

        if isinstance(candidate, bytes):
            try:
                candidate = candidate.decode('utf-8')
            except Exception:
                candidate = candidate.decode('latin1', errors='ignore')
        return str(candidate)

    def _update_score(self, vid, recog_content, gt_content, pred_detection,
                      gt_detection):
        # cls score
        correct = 0
        total = 0
        edit = 0

        # frame-wise accuracy accumulators
        for i in range(len(gt_content)):
            total += 1
            self.total_frame += 1
            if gt_content[i] == recog_content[i]:
                correct += 1
                self.total_correct += 1

        # edit score (sequence-level)
        edit_num = edit_score(recog_content, gt_content)
        edit += edit_num
        self.total_edit += edit_num

        # F1 accumulators per overlap; keep the last (common practice in this codebase)
        tp1 = fp1 = fn1 = 0.0
        for s in range(self.overlap_len):
            tpf, fpf, fnf = f_score(recog_content, gt_content, self.overlap[s])
            self.cls_tp[s] += tpf
            self.cls_fp[s] += fpf
            self.cls_fn[s] += fnf
            if s == self.overlap_len - 1:
                tp1, fp1, fn1 = tpf, fpf, fnf

        # accumulate video count
        self.total_video += 1

        # Skip heavy proposal/localization metric collection during training
        if not self.train_mode:
            # proposal score accumulation per AN
            for AN in range(self.max_proposal):
                AR = boundary_AR(pred_detection, gt_detection, self.overlap,
                                 max_proposal=(AN + 1))
                self.AR_at_AN[AN].append(AR)

            # localization score collections
            p_label, p_start, p_end, p_scores = pred_detection
            g_label, g_start, g_end, _ = gt_detection
            p_label = self._ensure_list(p_label)
            p_start = self._ensure_list(p_start)
            p_end = self._ensure_list(p_end)
            p_scores = self._ensure_list(p_scores)
            g_label = self._ensure_list(g_label)
            g_start = self._ensure_list(g_start)
            g_end = self._ensure_list(g_end)
            p_vid_list = self._expand_vid_to_length(vid, len(p_label))
            g_vid_list = self._expand_vid_to_length(vid, len(g_label))

            # collect predictions and GT for later DataFrame calculations
            self.pred_results_dict["video-id"].extend(self._ensure_list(p_vid_list))
            self.pred_results_dict["t_start"].extend(p_start)
            self.pred_results_dict["t_end"].extend(p_end)
            self.pred_results_dict["label"].extend(p_label)
            self.pred_results_dict["score"].extend(p_scores)

            self.gt_results_dict["video-id"].extend(self._ensure_list(g_vid_list))
            self.gt_results_dict["t_start"].extend(g_start)
            self.gt_results_dict["t_end"].extend(g_end)
            self.gt_results_dict["label"].extend(g_label)

        # compute single f1 at the last overlap threshold
        precision = tp1 / float(tp1 + fp1 + self.elps)
        recall = tp1 / float(tp1 + fn1 + self.elps)
        f1 = 2.0 * (precision * recall) / (precision + recall + self.elps)
        f1 = np.nan_to_num(f1)

        # Avoid ZeroDivisionError when there are no valid frames in this clip
        acc = correct / total if total > 0 else 0.0
        return f1, acc

    def _write_seg_file(self, input_data, write_name, write_path):
        recog_content = [line + "\n" for line in input_data]

        write_path = os.path.join(write_path, write_name + ".txt")
        f = open(write_path, "w")
        f.writelines(recog_content)
        f.close()

    def _transform_model_result(self, vid, outputs_np, gt_np, outputs_arr):
        # Align time dimension across pred/gt/scores to avoid length mismatch
        try:
            t_pred = int(outputs_np.shape[0])
        except Exception:
            t_pred = len(outputs_np)
        try:
            t_gt = int(gt_np.shape[0])
        except Exception:
            t_gt = len(gt_np)
        try:
            t_score = int(outputs_arr.shape[-1])
        except Exception:
            t_score = t_pred
        # Primary alignment by common min length
        T = min(t_pred, t_gt, t_score)
        # Fallback: if score length is 0 but pred/gt exist, still compare cls acc
        if T <= 0:
            T = min(t_pred, t_gt)
        if T < 0:
            T = 0

        # Slice/alignment for pred/gt
        outputs_np = outputs_np[:T]
        gt_np = gt_np[:T]

        # Ensure score tensor has a trailing length of T
        try:
            last_len = int(outputs_arr.shape[-1])
        except Exception:
            last_len = T
        if T > 0:
            if last_len == 0:
                # fabricate a zero score map [C, T] if missing
                C = len(self.actions_dict)
                outputs_arr = np.zeros((C, T), dtype=float)
            elif last_len != T:
                try:
                    outputs_arr = outputs_arr[..., :T]
                except Exception:
                    C = len(self.actions_dict)
                    outputs_arr = np.zeros((C, T), dtype=float)

        # Map id->label safely; unknown/ignore ids (e.g., -100) -> 'None' (treated as background)
        id2label = {v: k for k, v in self.actions_dict.items()}
        def _safe_label(idx):
            try:
                return id2label.get(int(idx), 'None')
            except Exception:
                return 'None'

        recog_content = [_safe_label(outputs_np[i]) for i in range(T)]
        gt_content = [_safe_label(gt_np[i]) for i in range(T)]

        if self.file_output is True and self.train_mode is False:
            vid_name = self._resolve_vid_identifier(vid)
            self._write_seg_file(gt_content, vid_name + '-gt', self.output_dir)
            self._write_seg_file(recog_content, vid_name + '-pred', self.output_dir)

        pred_detection = get_labels_scores_start_end_time(
            outputs_arr, recog_content, self.actions_dict)
        gt_detection = get_labels_scores_start_end_time(
            np.ones(outputs_arr.shape), gt_content, self.actions_dict)
        return [recog_content, gt_content, pred_detection, gt_detection]

    def update(self, outputs):
        """update metrics during each iter
        """
        raise NotImplementedError

    def _compute_metrics(self):
        # cls metric
        Acc = 100 * float(self.total_correct) / (self.total_frame + self.elps)
        Edit = (1.0 * self.total_edit) / (self.total_video + self.elps)
        Fscore = dict()
        for s in range(self.overlap_len):
            precision = self.cls_tp[s] / float(self.cls_tp[s] + self.cls_fp[s] + self.elps)
            recall = self.cls_tp[s] / float(self.cls_tp[s] + self.cls_fn[s] + self.elps)

            f1 = 2.0 * (precision * recall) / (precision + recall + self.elps)

            f1 = np.nan_to_num(f1) * 100
            Fscore[self.overlap[s]] = f1

        # proposal metric (skip or safe-defaults during training or when empty)
        AUC = 0.0
        AR_at_AN1 = 0.0
        AR_at_AN5 = 0.0
        AR_at_AN15 = 0.0
        if not self.train_mode:
            try:
                proposal_AUC = np.array(self.AR_at_AN, dtype=float) * 100
                if proposal_AUC.ndim == 2 and proposal_AUC.size > 0:
                    AUC = float(np.mean(proposal_AUC))
                    # Guard index ranges
                    if proposal_AUC.shape[0] > 0:
                        AR_at_AN1 = float(np.mean(proposal_AUC[0, :]))
                    if proposal_AUC.shape[0] > 4:
                        AR_at_AN5 = float(np.mean(proposal_AUC[4, :]))
                    if proposal_AUC.shape[0] > 14:
                        AR_at_AN15 = float(np.mean(proposal_AUC[14, :]))
            except Exception:
                # keep defaults
                pass

        # localization metric (skip or safe-defaults during training or when empty)
        mAP = np.zeros_like(self.tiou_thresholds, dtype=float)
        average_mAP = 0.0
        if not self.train_mode:
            try:
                prediction = pd.DataFrame(self.pred_results_dict)
                ground_truth = pd.DataFrame(self.gt_results_dict)
                if len(prediction) > 0 and len(ground_truth) > 0:
                    ap = wrapper_compute_average_precision(prediction, ground_truth,
                                                           self.tiou_thresholds,
                                                           self.actions_dict)
                    mAP = ap.mean(axis=1) * 100
                    average_mAP = float(mAP.mean())
            except Exception:
                # keep defaults
                pass

        # Ensure mAP is a 1D array to avoid scalar indexing errors
        try:
            if np.isscalar(mAP) or (hasattr(mAP, 'ndim') and mAP.ndim == 0):
                mAP = np.array([float(mAP)], dtype=float)
        except Exception:
            # fallback: wrap into array
            mAP = np.array([0.0], dtype=float)

        # save metric
        metric_dict = dict()
        metric_dict['Acc'] = Acc
        metric_dict['Edit'] = Edit
        for s in range(len(self.overlap)):
            metric_dict['F1@{:0.2f}'.format(
                self.overlap[s])] = Fscore[self.overlap[s]]
        metric_dict['Auc'] = AUC
        metric_dict['AR@AN1'] = AR_at_AN1
        metric_dict['AR@AN5'] = AR_at_AN5
        metric_dict['AR@AN15'] = AR_at_AN15
        metric_dict['mAP@0.5'] = float(mAP[0]) if len(mAP) > 0 else 0.0
        metric_dict['avg_mAP'] = average_mAP

        return metric_dict

    def _log_metrics(self, metric_dict):
        # log metric
        log_mertic_info = "dataset model performence: "
        # preds ensemble
        log_mertic_info += "Acc: {:.4f}, ".format(metric_dict['Acc'])
        log_mertic_info += 'Edit: {:.4f}, '.format(metric_dict['Edit'])
        for s in range(len(self.overlap)):
            log_mertic_info += 'F1@{:0.2f}: {:.4f}, '.format(
                self.overlap[s],
                metric_dict['F1@{:0.2f}'.format(self.overlap[s])])

        # boundary metric
        log_mertic_info += "Auc: {:.4f}, ".format(metric_dict['Auc'])
        log_mertic_info += "AR@AN1: {:.4f}, ".format(metric_dict['AR@AN1'])
        log_mertic_info += "AR@AN5: {:.4f}, ".format(metric_dict['AR@AN5'])
        log_mertic_info += "AR@AN15: {:.4f}, ".format(metric_dict['AR@AN15'])

        # localization metric
        log_mertic_info += "mAP@0.5: {:.4f}, ".format(metric_dict['mAP@0.5'])
        log_mertic_info += "avg_mAP: {:.4f}, ".format(metric_dict['avg_mAP'])
        self.logger.info(log_mertic_info)

    def _clear_for_next_epoch(self):
        # clear for next epoch
        # cls
        self.cls_tp = np.zeros(self.overlap_len)
        self.cls_fp = np.zeros(self.overlap_len)
        self.cls_fn = np.zeros(self.overlap_len)
        self.total_correct = 0
        self.total_edit = 0
        self.total_frame = 0
        self.total_video = 0
        # proposal
        self.AR_at_AN = [[] for _ in range(self.max_proposal)]
        # localization
        self.pred_results_dict = {
            "video-id": [],
            "t_start": [],
            "t_end": [],
            "label": [],
            "score": []
        }
        self.gt_results_dict = {
            "video-id": [],
            "t_start": [],
            "t_end": [],
            "label": []
        }

    def accumulate(self):
        """accumulate metrics when finished all iters.
        """
        raise NotImplementedError