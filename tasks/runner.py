'''
Author: Thyssen Wen
Date: 2022-03-21 15:22:51
LastEditors  : Thyssen Wen
LastEditTime : 2022-07-16 09:57:23
Description: runner script
FilePath     : /ETESVS/tasks/runner.py
'''
import torch
import time
from utils.logger import log_batch
import torch.distributed as dist

from utils.logger import get_logger
import numpy as np
import os
import psutil
import gc
from datetime import datetime


def reduce_mean(tensor, nprocs):
    rt = tensor.clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)
    rt /= nprocs
    return rt


def _to_gb(x_bytes):
    return x_bytes / (1024 ** 3)


def _approx_bytes(x):
    try:
        import numpy as _np
    except Exception:
        _np = None
    try:
        if x is None:
            return 0
        if torch.is_tensor(x):
            return x.element_size() * x.nelement()
        if _np is not None and isinstance(x, _np.ndarray):
            return int(x.nbytes)
        if isinstance(x, (bytes, bytearray)):
            return len(x)
        if isinstance(x, (list, tuple)):
            return sum(_approx_bytes(xx) for xx in x)
    except Exception:
        pass
    return 0


def _approx_list_bytes(items):
    try:
        return sum(_approx_bytes(it) for it in (items or []))
    except Exception:
        return 0


def _bytes_str(n):
    try:
        n = float(n)
    except Exception:
        return str(n)
    units = ["B", "KB", "MB", "GB", "TB"]
    i = 0
    while n >= 1024 and i < len(units) - 1:
        n /= 1024.0
        i += 1
    return f"{n:.2f}{units[i]}"


class Runner():
    def __init__(self,
                 logger,
                 video_batch_size,
                 Metric,
                 cfg,
                 model,
                 post_processing,
                 record_dict=None,
                 criterion=None,
                 optimizer=None,
                 use_amp=False,
                 nprocs=1,
                 local_rank=-1,
                 runner_mode='train'):
        self.optimizer = optimizer
        self.logger = logger
        self.video_batch_size = video_batch_size
        self.Metric = Metric
        self.record_dict = record_dict
        self.cfg = cfg
        self.model = model
        self.criterion = criterion
        self.post_processing = post_processing
        self.nprocs = nprocs
        self.local_rank = local_rank
        self.use_amp = use_amp
        self._printed_gt = False
        self._grad_logged = False

        # debug memory/log toggle (default off; enable by SVTAS_MEMDEBUG=1)
        self._memdebug = os.getenv("SVTAS_MEMDEBUG", "0") != "0"
        if os.getenv("SVTAS_DEBUG", "0") != "0":
            # enable memdebug with generic debug switch too
            self._memdebug = True
        self._memlog_every = int(os.getenv("SVTAS_MEMLOG_EVERY", "1"))
        self._last_memlog_step = -1
        self._force_gc = os.getenv("SVTAS_FORCE_GC", "0") == "1"
        self._dbg_logged_pred = False

        # self.writer = get_logger(name="SVTAS", tensorboard=True)
        # self.step = 1
        # self.cnt = 1

        assert runner_mode in ['train', 'validation', 'test'], "Not support this runner mode: " + runner_mode
        self.runner_mode = runner_mode

    def _init_loss_dict(self):
        self.loss_dict = {}
        if self.record_dict is not None:
            for key, _ in self.record_dict.items():
                if key.endswith("loss"):
                    self.loss_dict[key] = 0.

    def _update_loss_dict(self, input_loss_dict):
        for key, _ in self.loss_dict.items():
            self.loss_dict[key] = self.loss_dict[key] + input_loss_dict[key].detach().clone()

    def _distribute_sync_loss_dict(self):
        for key, value in self.loss_dict.items():
            if key != "loss":
                self.loss_dict[key] = reduce_mean(value, self.nprocs)

    def _log_loss_dict(self):
        for key, value in self.loss_dict.items():
            try:
                if torch.is_tensor(value):
                    v = value.item()
                else:
                    v = float(value)
            except Exception:
                try:
                    v = float(value)
                except Exception:
                    v = 0.0
            self.record_dict[key].update(v, self.video_batch_size)

    def _log_mem(self, tag, extra=None):
        if not self._memdebug:
            return
        try:
            p = psutil.Process(os.getpid())
            rss_gb = _to_gb(p.memory_info().rss)
            hwm_kb = 0
            try:
                with open(f"/proc/{os.getpid()}/status", "r") as f:
                    for line in f:
                        if line.startswith("VmHWM:"):
                            hwm_kb = int(line.split()[1])
                            break
            except Exception:
                pass
            hwm_gb = hwm_kb / (1024 ** 2) if hwm_kb else 0.0

            cuda_alloc_gb = 0.0
            cuda_rsrv_gb = 0.0
            if torch.cuda.is_available():
                try:
                    cuda_alloc_gb = _to_gb(torch.cuda.memory_allocated())
                    cuda_rsrv_gb = _to_gb(torch.cuda.memory_reserved())
                except Exception:
                    pass

            ts = datetime.now().strftime("%H:%M:%S")
            msg = (f"[MEM {ts}] {tag} | RSS={rss_gb:.2f}GB HWM={hwm_gb:.2f}GB "
                   f"CUDA alloc={cuda_alloc_gb:.2f}GB reserved={cuda_rsrv_gb:.2f}GB")
            if extra:
                msg += f" | {extra}"
            self.logger.info(msg)
        except Exception:
            pass

    def _module_grad_norm(self, module):
        total_sq = 0.0
        counted = 0
        for param in module.parameters():
            if param.grad is None:
                continue
            grad = param.grad.detach()
            total_sq += grad.pow(2).sum().item()
            counted += 1
        if counted == 0 or total_sq <= 0.0:
            return 0.0
        return float(total_sq ** 0.5)

    def _log_grad_norm_once(self):
        if self._grad_logged or self.runner_mode not in ['train']:
            return
        try:
            module = self.model.module if hasattr(self.model, "module") else self.model
            norms = {}
            backbone = getattr(module, "backbone", None)
            head = getattr(module, "head", None)
            if backbone is not None:
                norms['backbone'] = self._module_grad_norm(backbone)
            if head is not None:
                norms['head'] = self._module_grad_norm(head)
            if norms:
                msg = " ".join(f"{k}={v:.6f}" for k, v in norms.items())
            else:
                msg = "no-modules"
            self.logger.info(f"[GRAD-NORM] {msg}")
        except Exception as exc:
            self.logger.info(f"[GRAD-NORM] Failed to compute: {exc}")
        finally:
            self._grad_logged = True

    def epoch_init(self):
        # batch videos sampler
        self._init_loss_dict()
        self.seg_acc = 0.
        self.post_processing.init_flag = False
        self.current_step = 0
        self.current_step_vid_list = None
        self._grad_logged = False

        # Unify BN behavior across train/val for batch_size=1: set all BatchNorm layers to eval mode
        try:
            bn_count = 0
            drop_count = 0
            for m in self.model.modules():
                # Freeze BN running stats and use eval forward
                if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)):
                    m.eval()
                    # Optional: stop updating running stats
                    if hasattr(m, 'track_running_stats'):
                        m.track_running_stats = False
                    bn_count += 1
                # Note: Dropout remains controlled by model.train()/eval() below
                if isinstance(m, (torch.nn.Dropout, torch.nn.Dropout2d, torch.nn.Dropout3d)):
                    drop_count += 1
            self.logger.info(f"[BN-FREEZE] Set {bn_count} BatchNorm layers to eval; Dropout layers present: {drop_count}.")
        except Exception as e:
            self.logger.info(f"[BN-FREEZE] Failed to freeze BN: {e}")

        if self.runner_mode in ['train']:
            # Keep overall model in train to enable gradients and Dropout behavior if used
            self.model.train()
            self.b_tic = time.time()
            # reset recoder
            for _, recod in self.record_dict.items():
                recod.reset()

        elif self.runner_mode in ['validation', 'test']:
            # Validation/test: default eval; BN layers above are already forced to eval
            # Optional: allow mimicking train forward (dropout active) without gradients via SVTAS_VAL_TRAIN_MODE=1
            if os.getenv("SVTAS_VAL_TRAIN_MODE", "0") == "1":
                self.logger.info("[VAL-MODE] Using train() during validation/test (no_grad).")
                self.model.train()
            else:
                self.model.eval()
            self.b_tic = time.time()
            # reset recoder
            for _, recod in self.record_dict.items():
                recod.reset()

        self._log_mem("epoch_init")

    def batch_end_step(self, sliding_num, vid_list, step, epoch):
        if self.runner_mode in ['train']:
            self.optimizer.step()
            self.optimizer.zero_grad()

        # clear memory buffer
        if self.nprocs > 1:
            self.model.module._clear_memory_buffer()
        else:
            self.model._clear_memory_buffer()

        # self._log_mem("batch_end_step:after_clear_buffer")
        # self._log_mem("batch_end_step:before_postproc_output")

        # Safeguard: only flush postproc output if it has been initialized for this step
        pred_score_list = []
        pred_cls_list = []
        ground_truth_list = []
        did_output = False
        if getattr(self.post_processing, 'init_flag', False):
            pred_score_list, pred_cls_list, ground_truth_list = self.post_processing.output()
            did_output = True
        # Optional debug checks after post_processing.output()
        if self._memdebug:
            try:
                import numpy as _np
                _ncls = len(self.Metric.actions_dict) if hasattr(self.Metric, "actions_dict") else "NA"
                _arr = _np.array(pred_cls_list[0])
                self.logger.info(f"[CHK-PRED] pred_cls[0] shape={_arr.shape} min={_arr.min()} max={_arr.max()} n_classes={_ncls}")
            except Exception as e:
                self.logger.info(f"[CHK-PRED] range check failed: {e}")

        if self._memdebug:
            try:
                n_scores = len(pred_score_list) if hasattr(pred_score_list, '__len__') else -1
                n_cls = len(pred_cls_list) if hasattr(pred_cls_list, '__len__') else -1
                n_gt = len(ground_truth_list) if (ground_truth_list is not None and hasattr(ground_truth_list, '__len__')) else 0
                b_scores = _approx_list_bytes(pred_score_list)
                b_cls = _approx_list_bytes(pred_cls_list)
                b_gt = _approx_list_bytes(ground_truth_list) if ground_truth_list is not None else 0
                extra = (f"pred_scores={n_scores} (~{_bytes_str(b_scores)}), "
                         f"pred_cls={n_cls} (~{_bytes_str(b_cls)}), "
                         f"gt={n_gt} (~{_bytes_str(b_gt)})")
                # self._log_mem("batch_end_step:after_postproc_output", extra)
            except Exception:
                self._log_mem("batch_end_step:after_postproc_output")

        outputs = dict(predict=pred_cls_list, output_np=pred_score_list)
        vid = self.current_step_vid_list
        if os.getenv('SVTAS_DEBUG', '0') != '0':
            try:
                # Log which videos this step covers
                self.logger.info(f"[STEP] step={step} vids={vid}")
            except Exception:
                pass

        if self.runner_mode in ['validation', 'test']:
            if self.nprocs > 1:
                collect_dict = dict(
                    predict=pred_cls_list,
                    output_np=pred_score_list,
                    ground_truth=ground_truth_list,
                    vid=self.current_step_vid_list
                )
                gather_objects = [collect_dict for _ in range(self.nprocs)]
                output_list = [None for _ in range(self.nprocs)]
                dist.all_gather_object(output_list, gather_objects[dist.get_rank()])
                # collect
                pred_cls_list_i = []
                pred_score_list_i = []
                ground_truth_list_i = []
                vid_i = []
                for output_dict in output_list:
                    pred_cls_list_i = pred_cls_list_i + output_dict["predict"]
                    pred_score_list_i = pred_score_list_i + output_dict["output_np"]
                    ground_truth_list_i = ground_truth_list_i + output_dict["ground_truth"]
                    vid_i = vid_i + output_dict["vid"]
                outputs = dict(predict=pred_cls_list_i,
                                output_np=pred_score_list_i)
                ground_truth_list = ground_truth_list_i
                vid = vid_i

        # In validation/test mode, print head-10 of predictions vs gt for quick inspection
        if self.runner_mode in ['validation', 'test']:
            try:
                # Ensure lists are present
                n_pred = len(pred_cls_list) if hasattr(pred_cls_list, '__len__') else 0
                n_gt = len(ground_truth_list) if hasattr(ground_truth_list, '__len__') else 0
                if n_pred > 0 and n_gt > 0:
                    max_samples = min(n_pred, n_gt)
                    for bs in range(min(max_samples, 4)):  # limit to first 4 samples to avoid spam
                        vname = vid[bs] if isinstance(vid, list) and bs < len(vid) else str(bs)
                        try:
                            pred_arr = np.array(pred_cls_list[bs]).astype(int, copy=False)
                        except Exception:
                            pred_arr = np.atleast_1d(pred_cls_list[bs])
                        try:
                            gt_arr = np.array(ground_truth_list[bs]).astype(int, copy=False)
                        except Exception:
                            gt_arr = np.atleast_1d(ground_truth_list[bs])
                        head_len = 10
                        pred_head = pred_arr[:head_len].tolist() if pred_arr.size else []
                        gt_head = gt_arr[:head_len].tolist() if gt_arr.size else []
                        self.logger.info(f"[VAL-HEAD] vid={vname} T_valid_pred={pred_arr.size} T_valid_gt={gt_arr.size} pred_head10={pred_head} gt_head10={gt_head}")
                else:
                    # No valid outputs for this step
                    self.logger.info("[VAL-HEAD] No predictions/gt available for this step (possibly padding-only windows).")
            except Exception as e:
                self.logger.info(f"[VAL-HEAD] logging failed: {e}")

        # === GT sanity check & sanitize (avoid "XXX is not in list") ===
        try:
            # Collect valid label ids from Metric.actions_dict (values are ids)
            actions_values = None
            if hasattr(self.Metric, 'actions_dict') and isinstance(self.Metric.actions_dict, dict):
                try:
                    actions_values = set(self.Metric.actions_dict.values())
                except Exception:
                    actions_values = None
            ignore_idx = getattr(self.Metric, 'ignore_index', -100)

            def _to_numpy_safe(x):
                if x is None:
                    return None
                if torch.is_tensor(x):
                    return x.detach().cpu().numpy()
                try:
                    return np.array(x)
                except Exception:
                    return None

            # Check lengths consistency (best-effort)
            if self._memdebug:
                try:
                    if isinstance(pred_cls_list, list) and ground_truth_list is not None and isinstance(ground_truth_list, list):
                        if len(pred_cls_list) != len(ground_truth_list):
                            self.logger.warning(f"[GT-CHECK] pred_cls_list len={len(pred_cls_list)} != gt len={len(ground_truth_list)}; vid_len={len(vid) if isinstance(vid, list) else 'NA'}")
                except Exception:
                    pass

            if ground_truth_list is not None and actions_values is not None:
                new_gt_list = []
                for gi, g in enumerate(ground_truth_list):
                    g_np = _to_numpy_safe(g)
                    if g_np is None:
                        new_gt_list.append(g)
                        continue
                    try:
                        # Build mask for labels NOT in allowed set and not equal to ignore_index
                        bad_mask = ~(np.isin(g_np, list(actions_values)) | (g_np == ignore_idx))
                        bad_cnt = int(bad_mask.sum())
                    except Exception:
                        bad_cnt = 0
                        bad_mask = None
                    if bad_cnt > 0 and self._memdebug:
                        # Log a small sample of offending ids and the corresponding video id (if available)
                        try:
                            uniq_bad = np.unique(g_np[bad_mask])[:10].tolist()
                        except Exception:
                            uniq_bad = []
                        vid_str = vid[gi] if isinstance(vid, list) and gi < len(vid) else 'NA'
                        self.logger.warning(f"[GT-CHECK] Found {bad_cnt} invalid labels in sample #{gi} (vid={vid_str}); examples={uniq_bad}. Map to ignore_index={ignore_idx}.")
                    if bad_cnt > 0:
                        try:
                            g_np = g_np.copy()
                            g_np[bad_mask] = ignore_idx
                        except Exception:
                            pass
                    new_gt_list.append(g_np.tolist() if hasattr(g_np, 'tolist') else g_np)
                ground_truth_list = new_gt_list

            # One-time friendly head print when things look fine
            if self._memdebug and (not getattr(self, '_printed_gt', False)) and ground_truth_list is not None and len(ground_truth_list) > 0:
                try:
                    head = np.array(ground_truth_list[0]).flatten()[:20].tolist()
                    n_classes = len(actions_values) if actions_values is not None else 'NA'
                    self.logger.info(f"[GT-CHECK] First window GT head20: {head} (num_valid_classes={n_classes}, ignore_index={ignore_idx})")
                except Exception:
                    pass
        except Exception as e:
            if self._memdebug:
                self.logger.warning(f"[GT-CHECK] Sanity-check failed: {e}")

        # --- Pack variable-length GT into fixed (B, T_max) ndarray for Metric.update ---
        try:
            ignore_idx = getattr(self.Metric, "ignore_index", -100)
            gt_np = ground_truth_list
            if isinstance(ground_truth_list, list) and len(ground_truth_list) > 0:
                # flatten per-sample and compute max length
                lengths = []
                flat_list = []
                for g in ground_truth_list:
                    try:
                        arr = np.array(g).reshape(-1)
                    except Exception:
                        arr = np.atleast_1d(g)
                    flat_list.append(arr)
                    lengths.append(int(arr.shape[0]))
                B = len(flat_list)
                T_max = max(lengths) if lengths else 0
                gt_np = np.full((B, T_max), ignore_idx, dtype=np.int64)
                for i, arr in enumerate(flat_list):
                    L = int(arr.shape[0])
                    if L > 0:
                        gt_np[i, :L] = arr[:L]
                if self._memdebug:
                    try:
                        self.logger.info(f"[CHK-METRIC-IN] gt_np shape={gt_np.shape} B={gt_np.shape[0]} T_max={gt_np.shape[1]} ignore={ignore_idx}")
                    except Exception:
                        pass
            else:
                # best-effort cast
                try:
                    gt_np = np.array(ground_truth_list)
                except Exception:
                    gt_np = ground_truth_list
        except Exception as _e_pack:
            if self._memdebug:
                self.logger.warning(f"[GT-PACK] packing failed: {_e_pack}")
            gt_np = ground_truth_list

        # self._log_mem("batch_end_step:before_metric_update")

        if did_output:
            # Skip metric update if all GT frames are ignore_index (padding-only or invalid window)
            try:
                ignore_idx = getattr(self.Metric, "ignore_index", -100)
                valid_counts = None
                if isinstance(gt_np, np.ndarray) and gt_np.ndim == 2:
                    valid_counts = (gt_np != ignore_idx).sum(axis=1)
                elif isinstance(gt_np, list):
                    # best-effort count per sample
                    valid_counts = np.array([np.sum(np.array(g) != ignore_idx) for g in gt_np])
                if valid_counts is not None and int(valid_counts.sum()) == 0:
                    self.logger.info("[METRIC] Skip update: zero valid GT frames across batch.")
                    f1, acc = 0.0, 0.0
                else:
                    f1, acc = self.Metric.update(vid, gt_np, outputs)
            except Exception:
                f1, acc = self.Metric.update(vid, gt_np, outputs)
        else:
            # No output to accumulate (e.g., sentinel/empty init). Use zeros.
            f1, acc = 0.0, 0.0
        if os.getenv('SVTAS_DEBUG', '0') != '0':
            try:
                import numpy as _np
                ncls = len(self.Metric.actions_dict)
                # summarize per-sample top classes
                for bs in range(min(len(outputs['predict']), 4)):
                    pred = outputs['predict'][bs]
                    if not isinstance(pred, list):
                        pred = pred.tolist()
                    uniq, cnt = _np.unique(_np.asarray(pred, dtype=int), return_counts=True)
                    order = _np.argsort(-cnt)
                    top = [(int(uniq[i]), int(cnt[i])) for i in order[:8]]
                    vname = vid[bs] if isinstance(vid, list) and bs < len(vid) else 'NA'
                    self.logger.info(f"[STEP-HIST] vid={vname} top_pred_classes={top}")
            except Exception:
                pass

        # self._log_mem("batch_end_step:after_metric_update")

        # Prepare for the next step: set the upcoming vid list and pre-init if non-empty.
        self.current_step_vid_list = vid_list
        if len(self.current_step_vid_list) > 0:
            self.post_processing.init_scores(sliding_num, len(vid_list))
            # self._log_mem("batch_end_step:after_init_scores_next_step")
        

        if self.nprocs > 1:
            torch.distributed.barrier()
            self._distribute_sync_loss_dict()

        # logger
        if self.runner_mode in ['train']:
            self.record_dict['lr'].update(self.optimizer.state_dict()['param_groups'][0]['lr'], self.video_batch_size)
        
        self._log_loss_dict()
        self.record_dict['batch_time'].update(time.time() - self.b_tic)
        self.record_dict['F1@0.5'].update(f1, self.video_batch_size)
        self.record_dict['Acc'].update(acc, self.video_batch_size)
        self.record_dict['Seg_Acc'].update(self.seg_acc, self.video_batch_size)

        self._init_loss_dict()
        self.seg_acc = 0.

        if self.current_step % self.cfg.get("log_interval", 10) == 0:
            ips = "ips: {:.5f} instance/sec.".format(
                self.video_batch_size / self.record_dict["batch_time"].val)
            if self.runner_mode in ['train']:
                log_batch(self.record_dict, self.current_step, epoch + 1, self.cfg.epochs, "train", ips, self.logger)
            elif self.runner_mode in ['validation']:
                log_batch(self.record_dict, self.current_step, epoch + 1, self.cfg.epochs, "validation", ips, self.logger)
            elif self.runner_mode in ['test']:
                log_batch(self.record_dict, self.current_step, 1, 1, "test", ips, self.logger)

        # if self._memdebug and (self.current_step % max(1, self._memlog_every) == 0):
        #     gc.collect()
        #     if torch.cuda.is_available():
        #         torch.cuda.empty_cache()
        #     # self._log_mem("batch_end_step:after_gc")

        # if self._force_gc:
        #     gc.collect()
        #     if torch.cuda.is_available():
        #         torch.cuda.empty_cache()
        #     self._log_mem("batch_end_step:forced_gc")

        self.b_tic = time.time()

        self.current_step = step
    
    def _model_forward(self, data_dict):
        # move data
        input_data = {}
        for key, value in data_dict.items():
            if torch.is_tensor(value):
                input_data[key] = value.cuda()

        # self._log_mem("before_model_forward")
        outputs = self.model(input_data)
        loss_dict = self.criterion(outputs, input_data)
        if self._memdebug:
            try:
                if torch.is_tensor(outputs):
                    s = tuple(outputs.shape)
                    try:
                        _min = float(outputs.min().item())
                        _max = float(outputs.max().item())
                    except Exception:
                        _min, _max = float('nan'), float('nan')
                    # self.logger.info(f"[DBG] model outputs tensor shape={s} min={_min:.4f} max={_max:.4f}")
                elif isinstance(outputs, dict) and 'score' in outputs and torch.is_tensor(outputs['score']):
                    s = tuple(outputs['score'].shape)
                    # self.logger.info(f"[DBG] model outputs['score'].shape={s}")
            except Exception:
                pass
        # self._log_mem("after_model_forward")

        loss = loss_dict["loss"]
        if self.runner_mode in ['train']:
            if self.use_amp is True:
                _amp = None
                try:
                    from apex import amp as _amp  # type: ignore
                except Exception:
                    _amp = None
                if _amp is not None:
                    with _amp.scale_loss(loss, self.optimizer) as scaled_loss:
                        scaled_loss.backward()
                else:
                    # Fallback if apex/amp is not available
                    loss.backward()
            else:
                loss.backward()
            self._log_grad_norm_once()

        try:
            if self.runner_mode in ['train']:
                for k in list(input_data.keys()):
                    del input_data[k]
                # do not delete outputs / loss_dict since they are returned
        except Exception:
            pass
        
        if not torch.is_tensor(outputs):
            outputs = outputs[-1]
            
        return outputs, loss_dict

    def run_one_clip(self, data_dict):
        vid_list = data_dict['vid_list']
        sliding_num = data_dict['sliding_num']
        idx = data_dict['current_sliding_cnt']
        labels = data_dict['labels']

        if self._memdebug and (self._last_memlog_step != self.current_step):
            # self._log_mem(f"run_one_clip:start step={self.current_step} idx={idx}/{sliding_num}")
            self._last_memlog_step = self.current_step

        # train segment
        if self.nprocs > 1 and idx < sliding_num - 1 and self.use_amp is False:
            with self.model.no_sync():
                # multi-gpus
                score, loss_dict = self._model_forward(data_dict)
        else:
            # single gpu
            score, loss_dict = self._model_forward(data_dict)

        # self._log_mem("run_one_clip:after_forward")

        # Debug: inspect predicted class distribution for the first clip
        if self._memdebug and not self._dbg_logged_pred:
            try:
                if torch.is_tensor(score) and score.dim() == 4:
                    # [stage, N, C, T]
                    last = score[-1]
                    n, c, t = last.shape
                    # only sample first instance
                    pred0 = last[0].argmax(dim=0).detach().cpu().numpy()
                    import numpy as _np
                    uniq, cnt = _np.unique(pred0, return_counts=True)
                    # show top counts
                    order = _np.argsort(-cnt)
                    top = [(int(uniq[i]), int(cnt[i])) for i in order[:10]]
                    self.logger.info(f"[DBG] first-sample pred hist (class,count) top10: {top}; C={c} T={t}")
                    self._dbg_logged_pred = True
            except Exception as e:
                self.logger.info(f"[DBG] pred hist failed: {e}")

        # score = score.unsqueeze(0)
        # score = torch.nn.functional.interpolate(
        #     input=score,
        #     scale_factor=[1, 4],
        #     mode="nearest")
            
        with torch.no_grad():
            if self.post_processing.init_flag is not True:
                if self._memdebug:
                    self.logger.info(f"[DBG] post_processing.init_scores(sliding_num={sliding_num}, batch={len(vid_list)})")
                self._log_mem("run_one_clip:before_init_scores")
                self.post_processing.init_scores(sliding_num, len(vid_list))
                # Attach meta for detailed GT debug
                try:
                    self.post_processing._meta_vids = list(vid_list)
                    if 'label_path_list' in data_dict:
                        self.post_processing._meta_label_path = list(data_dict['label_path_list'])
                    else:
                        self.post_processing._meta_label_path = [None] * len(vid_list)
                    if 'video_length_list' in data_dict:
                        self.post_processing._meta_video_length = list(data_dict['video_length_list'])
                    else:
                        self.post_processing._meta_video_length = [None] * len(vid_list)
                except Exception:
                    pass
                self._log_mem("run_one_clip:after_init_scores")
                self.current_step_vid_list = vid_list
            self.seg_acc += self.post_processing.update(score, labels, idx) / sliding_num

            # self._log_mem("run_one_clip:after_postproc_update")

            # logger loss
            self._update_loss_dict(loss_dict)

    def run_one_iter(self, data, r_tic=None, epoch=None):
        # videos sliding stream train
        self.record_dict['reader_time'].update(time.time() - r_tic)

        if self._memdebug and (self._last_memlog_step != self.current_step):
            self._log_mem(f"run_one_iter:start step={self.current_step}")

        for sliding_seg in data:
            # one-time debug print of labels for the first seen sliding window
            if self._memdebug and (not getattr(self, "_printed_gt", False)) and ('labels' in sliding_seg):
                try:
                    lbl = sliding_seg['labels']
                    if torch.is_tensor(lbl):
                        # print head of the first sequence in the batch
                        if lbl.ndim >= 1:
                            head = lbl[0].detach().cpu().flatten().tolist()[:20]
                        else:
                            head = [lbl.detach().cpu().item()]
                    elif isinstance(lbl, (list, tuple)):
                        head = (lbl[0] if isinstance(lbl[0], (list, tuple)) else lbl)[:20]
                    else:
                        # best-effort for other types
                        head = list(lbl)[:20]
                    self.logger.info(f"[DEBUG] First window labels (head 20): {head}")
                except Exception as e:
                    self.logger.info(f"[DEBUG] First window labels print failed: {e}")
                self._printed_gt = True

            step = sliding_seg['step']
            vid_list = sliding_seg['vid_list']
            sliding_num = sliding_seg['sliding_num']
            idx = sliding_seg['current_sliding_cnt']
            # whether next step
            if self.current_step != step or (len(vid_list) <= 0 and step == 1):
                self.batch_end_step(sliding_num=sliding_num, vid_list=vid_list, step=step, epoch=epoch)

            if idx >= 0:
                self.run_one_clip(sliding_seg)
    
    def run_one_batch(self, data, r_tic=None, epoch=None):
        # videos batch train
        self.record_dict['reader_time'].update(time.time() - r_tic)

        for sliding_seg in data:
            step = self.current_step
            vid_list = sliding_seg['vid_list']
            sliding_num = sliding_seg['sliding_num']
            idx = sliding_seg['current_sliding_cnt']

            # run one batch
            self.run_one_clip(sliding_seg)
            self.batch_end_step(sliding_num=sliding_num, vid_list=vid_list, step=step, epoch=epoch)
            self.current_step = self.current_step + 1