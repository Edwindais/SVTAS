#!/usr/bin/env python3
import os
import sys
import argparse
import tempfile
import numpy as np
import torch

# Reuse SVTAS builders
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from utils.config import get_config
import model.builder as model_builder
import loader.builder as dataset_builder


# def write_predictions(pred, out_path):
#     """Write per-frame integer predictions to a txt file, one per line."""
#     os.makedirs(os.path.dirname(out_path), exist_ok=True)
#     with open(out_path, 'w') as f:
#         for p in pred:
#             f.write(str(int(p)) + "\n")


def compute_acc(pred, gt, ignore_idx=-100):
    pred = np.asarray(pred, dtype=np.int64)
    gt = np.asarray(gt, dtype=np.int64)
    L = min(len(pred), len(gt))
    pred = pred[:L]
    gt = gt[:L]
    valid = gt != ignore_idx
    valid_n = int(valid.sum())
    if valid_n == 0:
        return 0.0, 0
    correct = int((pred[valid] == gt[valid]).sum())
    return correct / valid_n, valid_n


def load_gt(gt_path):
    labels = []
    with open(gt_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # gt files may contain integers or padding markers like 'padding(>N)'
            if line.startswith('padding'):
                labels.append(-100)
            else:
                try:
                    labels.append(int(line))
                except Exception:
                    # fallback: unknown token treated as ignore
                    labels.append(-100)
    return labels

def load_mapping(map_path):
    id2txt = {}
    txt2id = {}
    with open(map_path, 'r') as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            parts = ln.split()
            if len(parts) >= 2:
                try:
                    idx = int(parts[0])
                    name = parts[1]
                    id2txt[idx] = name
                    txt2id[name] = idx
                except Exception:
                    pass
    return id2txt, txt2id


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser("Stream eval one video: write predictions and compute Acc")
    parser.add_argument('-c', '--config', type=str, required=True, help='yaml config path (split5)')
    parser.add_argument('-w', '--weights', type=str, required=True, help='checkpoint .pkl path')
    parser.add_argument('--video_id', type=str, required=True, help='video id (e.g., 36)')
    parser.add_argument('--gt_path', type=str, required=True, help='ground truth txt path for the video')
    parser.add_argument('--output_dir', type=str, default='.', help='dir to write predict_<vid>.txt')
    parser.add_argument('--train_like', action='store_true', help='use train() forward in eval (no_grad)')
    args = parser.parse_args()

    # Load cfg
    # Ensure LOCAL_RANK exists for logger setup
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(-1)
    cfg = get_config(args.config, overrides=[], tensorboard=False)

    # Build model and postproc
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model_builder.build_model(cfg.MODEL).to(device)
    post_processing = model_builder.build_post_precessing(cfg.POSTPRECESSING)

    # Load checkpoint
    ckpt = torch.load(args.weights, map_location=device)
    state_dicts = ckpt['model_state_dict']
    model.load_state_dict(state_dicts)

    # Freeze BN and choose mode
    for m in model.modules():
        if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)):
            m.eval()
            if hasattr(m, 'track_running_stats'):
                m.track_running_stats = False
    if args.train_like:
        model.train()
    else:
        model.eval()

    # Build single-video dataset/dataloader using existing pipeline
    sliding_concate_fn = dataset_builder.build_pipline(cfg.COLLATE)
    test_Pipeline = dataset_builder.build_pipline(cfg.PIPELINE.test)
    test_dataset_config = dict(cfg.DATASET.test)
    test_dataset_config['pipeline'] = test_Pipeline
    test_dataset_config['temporal_clip_batch_size'] = cfg.DATASET.get('temporal_clip_batch_size', 1)
    test_dataset_config['video_batch_size'] = 1
    test_dataset_config['local_rank'] = -1
    test_dataset_config['nprocs'] = 1

    # Create a temp bundle file containing only the requested video_id
    with tempfile.NamedTemporaryFile('w', delete=False, suffix='.bundle') as tf:
        tf.write(args.video_id + "\n")
        bundle_path = tf.name
    test_dataset_config['file_path'] = bundle_path

    dataloader = torch.utils.data.DataLoader(
        dataset_builder.build_dataset(test_dataset_config),
        batch_size=test_dataset_config['temporal_clip_batch_size'],
        num_workers=0,
        collate_fn=sliding_concate_fn)

    # Stream through sliding windows and collect per-frame predictions for the single video
    pred_total = []
    ignore_idx = int(cfg.POSTPRECESSING.get('ignore_index', -100))

    for sliding_batch in dataloader:
        # sliding_batch is a list of sliding segments dicts
        if not isinstance(sliding_batch, (list, tuple)):
            sliding_batch = [sliding_batch]
        # Initialize postproc once using the first segment's metadata
        if len(sliding_batch) > 0 and not getattr(post_processing, 'init_flag', False):
            first = sliding_batch[0]
            post_processing.init_scores(first['sliding_num'], len(first['vid_list']))
            # Attach minimal meta for postproc warnings
            try:
                post_processing._meta_vids = list(first['vid_list'])
                post_processing._meta_label_path = [args.gt_path] * len(first['vid_list'])
            except Exception:
                pass
        # Process each sliding segment
        found_last = False
        for seg in sliding_batch:
            vid_list = seg['vid_list']
            sliding_num = seg['sliding_num']
            idx = seg['current_sliding_cnt']
            labels = seg['labels']
            # Skip sentinel/end segments
            if idx is None or int(idx) < 0:
                continue
            # Prepare input_data from tensors
            input_data = {}
            for k, v in seg.items():
                if torch.is_tensor(v):
                    input_data[k] = v.to(device)
            # Ensure required keys exist and correct types
            if 'masks' not in input_data and isinstance(seg.get('masks'), np.ndarray):
                input_data['masks'] = torch.tensor(seg['masks']).to(device)
            if 'imgs' not in input_data and isinstance(seg.get('imgs'), np.ndarray):
                input_data['imgs'] = torch.tensor(seg['imgs']).to(device)
            outputs = model(input_data)
            if not torch.is_tensor(outputs):
                # follow Runner behavior: use last stage score
                outputs = outputs[-1]
            # Update postproc
            post_processing.update(outputs, labels, idx)
            # Mark last window of the step
            if int(idx) == int(sliding_num) - 1:
                found_last = True
        # Only flush when hitting the final window to avoid duplication
        if found_last:
            _, pred_cls_list, gt_list = post_processing.output()
            if len(pred_cls_list) > 0:
                # replace total with full sequence once
                pred_total = list(pred_cls_list[0])
            # Reset for potential next step (not expected for single video, but safe)
            post_processing.init_flag = False

    # Write predictions
    out_path = os.path.join(args.output_dir, f"predict_{args.video_id}.txt")
    # write_predictions(pred_total, out_path)

    # Compute Acc against GT
    # Prefer comparing in the same ID space; if GT is text, convert using mapping
    gt_raw = []
    with open(args.gt_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            gt_raw.append(line)
    # Load mapping from cfg
    map_path = cfg.DATASET.test.get('actions_map_file_path', cfg.METRIC.get('actions_map_file_path', None))
    id2txt, txt2id = ({}, {})
    if map_path and os.path.isfile(map_path):
        id2txt, txt2id = load_mapping(map_path)
    # Normalize GT to ids
    gt_ids = []
    for token in gt_raw:
        if token.startswith('padding'):
            gt_ids.append(ignore_idx)
        else:
            try:
                # numeric
                gt_ids.append(int(token))
            except Exception:
                # text label
                gt_ids.append(txt2id.get(token, ignore_idx))
    acc, valid_n = compute_acc(pred_total, gt_ids, ignore_idx=ignore_idx)
    print(f"Video {args.video_id}: Acc={acc:.6f} over {valid_n} valid frames. Output: {out_path}")
    # Also write a text-version prediction for convenience
    if id2txt:
        out_txt_path = os.path.join(args.output_dir, f"predict_{args.video_id}_text.txt")
        # with open(out_txt_path, 'w') as f:
        #     for p in pred_total:
        #         f.write(id2txt.get(int(p), 'UNK') + "\n")
        print(f"Wrote text predictions: {out_txt_path}")

    # Diagnostics: per-class histogram and per-class accuracy
    try:
        pred_arr = np.asarray(pred_total, dtype=np.int64)
        gt_arr = np.asarray(gt_ids, dtype=np.int64)
        mask = gt_arr != ignore_idx
        classes = sorted(list(id2txt.keys())) if id2txt else sorted(list(set(gt_arr[mask].tolist() + pred_arr.tolist())))
        pred_hist = {int(k): int((pred_arr == k).sum()) for k in classes}
        gt_hist = {int(k): int((gt_arr == k).sum()) for k in classes}
        print("Pred histogram:", {id2txt.get(k, k): v for k, v in pred_hist.items()})
        print("GT   histogram:", {id2txt.get(k, k): v for k, v in gt_hist.items()})
        # per-class accuracy on valid frames
        per_class_acc = {}
        for k in classes:
            valid_k = (gt_arr == k)
            n_k = int(valid_k.sum())
            if n_k > 0:
                per_class_acc[id2txt.get(k, k)] = float((pred_arr[valid_k] == gt_arr[valid_k]).mean())
        print("Per-class Acc:", per_class_acc)
    except Exception:
        pass

    # Cleanup temp bundle
    try:
        os.unlink(bundle_path)
    except Exception:
        pass


if __name__ == '__main__':
    main()
