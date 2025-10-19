'''
Author: Thyssen Wen
Date: 2022-03-21 11:12:50
LastEditors  : Thyssen Wen
LastEditTime : 2022-05-18 15:52:36
Description: metric class
FilePath     : /ETESVS/metric/temporal_action_segmentation/temporal_action_segmentation_metric.py
'''
import numpy as np
import os
from .temporal_action_segmentation_base_class import BaseTASegmentationMetric
from ..builder import METRIC

@METRIC.register()
class TASegmentationMetric(BaseTASegmentationMetric):
    """
    Test for Video Segmentation based model.
    """

    # Enhanced constructor with confusion tracking
    def __init__(self,
                 overlap,
                 actions_map_file_path,
                 train_mode=False,
                 file_output=False,
                 score_output=False,
                 gt_file_need=True,
                 output_format="txt",
                 output_dir="output/results/pred_gt_list/",
                 score_output_dir="output/results/analysis/"):
        super().__init__(overlap, actions_map_file_path, train_mode, file_output, score_output,
                         gt_file_need, output_format, output_dir, score_output_dir)
        # Build id->label map and num_classes
        try:
            id2label = {v: k for k, v in self.actions_dict.items()}
            self.num_classes = int(max(id2label.keys())) + 1 if len(id2label) > 0 else 0
        except Exception:
            self.num_classes = len(self.actions_dict)
        # Confusion matrix and per-class support for diagnostics (ignore -100)
        self._conf_mat = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        self._support = np.zeros((self.num_classes,), dtype=np.int64)

    def update(self, vid, ground_truth_batch, outputs):
        """update metrics during each iter
        """
        # list [N, T]
        predicted_batch = outputs['predict']
        # list [N, C, T]
        output_np_batch = outputs['output_np']
        debug_on = os.getenv('SVTAS_DEBUG', '0') != '0'
        if debug_on:
            try:
                import numpy as _np
                ncls = len(self.actions_dict)
                # Build histograms per sample
                for bs in range(len(predicted_batch)):
                    pred = predicted_batch[bs]
                    gt = ground_truth_batch[bs]
                    if not isinstance(pred, np.ndarray):
                        pred = pred.numpy()
                    if not isinstance(gt, np.ndarray):
                        gt = gt.numpy()
                    # clamp to [0, ncls-1] for hist, ignore -100
                    pred_hist = _np.bincount(_np.clip(_np.asarray(pred, dtype=int), 0, ncls-1), minlength=ncls)
                    gt_mask = _np.asarray(gt) >= 0
                    gt_safe = _np.clip(_np.asarray(gt, dtype=int), 0, ncls-1)
                    gt_hist = _np.bincount(gt_safe[gt_mask], minlength=ncls)
                    vid_name = self._resolve_vid_identifier(vid, bs)
                    self.logger.info(f"[HIST] vid={vid_name} pred_hist(nonzero)={[ (i,int(c)) for i,c in enumerate(pred_hist) if c>0 ]}")
                    self.logger.info(f"[HIST] vid={vid_name}   gt_hist(nonzero)={[ (i,int(c)) for i,c in enumerate(gt_hist) if c>0 ]}")
            except Exception as e:
                self.logger.info(f"[HIST] build hist failed: {e}")

        single_batch_f1 = 0.
        single_batch_acc = 0.
        # Be defensive: clamp to the min length across lists to avoid OOB when
        # vid length is temporarily shorter (e.g., step-boundary sentinel).
        n_pred = len(predicted_batch)
        n_out = len(output_np_batch)
        n_gt = len(ground_truth_batch)
        n_vid = len(vid) if isinstance(vid, (list, tuple, np.ndarray)) else n_pred
        n = min(n_pred, n_out, n_gt, n_vid)
        if n == 0:
            return 0.0, 0.0
        for bs in range(n):
            predicted = predicted_batch[bs]
            output_np = output_np_batch[bs]
            groundTruth = ground_truth_batch[bs]

            # Convert to numpy safely
            if isinstance(predicted, np.ndarray):
                outputs_np = predicted
            else:
                try:
                    outputs_np = predicted.detach().cpu().numpy()
                except Exception:
                    outputs_np = np.array(predicted)
            if isinstance(output_np, np.ndarray):
                outputs_arr = output_np
            else:
                try:
                    outputs_arr = output_np.detach().cpu().numpy()
                except Exception:
                    outputs_arr = np.array(output_np)
            if isinstance(groundTruth, np.ndarray):
                gt_np = groundTruth
            else:
                try:
                    gt_np = groundTruth.detach().cpu().numpy()
                except Exception:
                    gt_np = np.array(groundTruth)
            
            vid_bs = self._resolve_vid_identifier(vid, bs)
            if self.score_output is True and self.train_mode is False:
                score_output_path = os.path.join(self.score_output_dir, vid_bs + ".npy")
                np.save(score_output_path, output_np)
            result = self._transform_model_result(vid_bs, outputs_np, gt_np, outputs_arr)
            recog_content, gt_content, pred_detection, gt_detection = result
            # Base metric expects (vid, recog, gt, pred_detection, gt_detection)
            single_f1, acc = self._update_score(vid_bs, recog_content, gt_content, pred_detection, gt_detection)
            single_batch_f1 += single_f1
            # Update confusion/support using integer class ids (not label strings)
            try:
                # Align length defensively
                t_pred = int(outputs_np.shape[0]) if hasattr(outputs_np, 'shape') else len(outputs_np)
                t_gt = int(gt_np.shape[0]) if hasattr(gt_np, 'shape') else len(gt_np)
                T = min(t_pred, t_gt)
                if T > 0:
                    gt_ids = np.asarray(gt_np[:T], dtype=int)
                    pred_ids = np.asarray(outputs_np[:T], dtype=int)
                    valid_mask = gt_ids >= 0
                    gt_ids = gt_ids[valid_mask]
                    pred_ids = pred_ids[valid_mask]
                    # clip to valid class range
                    if self.num_classes > 0:
                        gt_ids = np.clip(gt_ids, 0, self.num_classes - 1)
                        pred_ids = np.clip(pred_ids, 0, self.num_classes - 1)
                    for p, t in zip(pred_ids, gt_ids):
                        self._conf_mat[p, t] += 1
                        self._support[t] += 1
            except Exception as e:
                if os.getenv('SVTAS_DEBUG', '0') != '0':
                    self.logger.info(f"[CONF] update failed: {e}")
            single_batch_acc += acc

        return single_batch_f1 / n, single_batch_acc / n

    def accumulate(self):
        """accumulate metrics when finished all iters and log class-wise diagnostics."""
        metric_dict = self._compute_metrics()
        self._log_metrics(metric_dict)
        # Class-wise accuracy: diag(conf)/support
        try:
            with np.errstate(divide='ignore', invalid='ignore'):
                cls_acc = np.nan_to_num(np.diag(self._conf_mat) / (self._support + self.elps))
            # Log top-5 classes by support and worst-5 by accuracy
            support_idx = np.argsort(self._support)[::-1]
            worst_idx = np.argsort(cls_acc)[:min(5, len(cls_acc))]
            id2label = {v: k for k, v in self.actions_dict.items()}
            msg1 = [f"{id2label.get(int(i), i)}: support={int(self._support[i])}, acc={cls_acc[i]:.3f}" for i in support_idx[:min(5, len(support_idx))]]
            msg2 = [f"{id2label.get(int(i), i)}: support={int(self._support[i])}, acc={cls_acc[i]:.3f}" for i in worst_idx]
            self.logger.info(f"[CLASSWISE] top-support classes: {msg1}")
            self.logger.info(f"[CLASSWISE] worst-acc classes: {msg2}")
        except Exception as e:
            if os.getenv('SVTAS_DEBUG', '0') != '0':
                self.logger.info(f"[CLASSWISE] logging failed: {e}")
        # clear for next epoch and reset confusion/support
        self._clear_for_next_epoch()
        self._conf_mat[:] = 0
        self._support[:] = 0
        return metric_dict
