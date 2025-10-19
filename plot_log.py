import re
import argparse
from collections import defaultdict
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ANSI_RE = re.compile(r'\x1B\[[0-9;]*[mK]')

LINE_RE = re.compile(
    r'epoch:\[\s*(\d+)/(?:\d+)\s*\].*?train step:\s*\d+.*?'
    r'loss:\s*([0-9.]+)\s+lr:\s*([0-9.]+)\s+F1@0\.50:\s*([0-9.]+)\s+Acc:\s*([0-9.]+)\s+Seg_Acc:\s*([0-9.]+).*?'
    r'batch_cost:\s*([0-9.]+)\s*sec,.*?reader_time:\s*([0-9.]+)\s*sec'
)

def clean_ansi(s: str) -> str:
    return ANSI_RE.sub('', s)

def parse_log(path: Path):
    per_epoch = defaultdict(lambda: defaultdict(list))
    with path.open('r', errors='ignore') as f:
        for line in f:
            if 'epoch:[' not in line or 'train step:' not in line:
                continue
            raw = clean_ansi(line.strip())
            m = LINE_RE.search(raw)
            if not m:
                continue
            epoch = int(m.group(1))
            loss, lr, f1, acc, seg_acc, batch_cost, reader_time = map(float, m.groups()[1:])
            per_epoch[epoch]['loss'].append(loss)
            per_epoch[epoch]['lr'].append(lr)
            per_epoch[epoch]['f1'].append(f1)
            per_epoch[epoch]['acc'].append(acc)
            per_epoch[epoch]['seg_acc'].append(seg_acc)
            per_epoch[epoch]['batch_cost'].append(batch_cost)
            per_epoch[epoch]['reader_time'].append(reader_time)
    # Build DataFrame
    rows_mean = []
    rows_last = []
    for epoch in sorted(per_epoch.keys()):
        d = per_epoch[epoch]
        def mean(k): return sum(d[k]) / len(d[k])
        def last(k): return d[k][-1]
        rows_mean.append({
            'epoch': epoch,
            'loss_mean': mean('loss'),
            'lr_mean': mean('lr'),
            'f1_mean': mean('f1'),
            'acc_mean': mean('acc'),
            'seg_acc_mean': mean('seg_acc'),
            'batch_cost_mean': mean('batch_cost'),
            'reader_time_mean': mean('reader_time'),
            'steps': len(d['loss'])
        })
        rows_last.append({
            'epoch': epoch,
            'loss_last': last('loss'),
            'lr_last': last('lr'),
            'f1_last': last('f1'),
            'acc_last': last('acc'),
            'seg_acc_last': last('seg_acc'),
            'batch_cost_last': last('batch_cost'),
            'reader_time_last': last('reader_time'),
            'steps': len(d['loss'])
        })
    df_mean = pd.DataFrame(rows_mean)
    df_last = pd.DataFrame(rows_last)
    return df_mean, df_last

def plot_metrics(df, out_prefix: Path, mode='mean'):
    # mode: 'mean' or 'last'
    suffix = f'_{mode}'
    x = df['epoch']
    plt.figure(figsize=(8,5))
    # 主指标曲线
    if f'f1{suffix}' in df.columns:
        plt.plot(x, df[f'f1{suffix}'], label='F1@0.50', color='#d62728', linewidth=1.6)
    # if f'acc{suffix}' in df.columns:
    #     plt.plot(x, df[f'acc{suffix}'], label='Acc', color='#2ca02c', linestyle='-', linewidth=1.6)
    if f'seg_acc{suffix}' in df.columns:
        plt.plot(x, df[f'seg_acc{suffix}'], label='Seg_Acc', color='#ff7f0e',  linewidth=1.6)
    if f'loss{suffix}' in df.columns:
        plt.plot(x, df[f'loss{suffix}'], label='Loss', color='#1f77b4',  linewidth=1.4)
    plt.xlabel('Epoch')
    plt.ylabel('Value')
    plt.title(f'Metrics ({mode})')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_prefix.with_name(out_prefix.name + f'_metrics_{mode}.png'), dpi=200)
    plt.close()

    # Optional timing plot
    plt.figure(figsize=(8,5))
    plt.plot(x, df[f'batch_cost{suffix}'], label='batch_cost (s)', color='#9467bd')
    plt.plot(x, df[f'reader_time{suffix}'], label='reader_time (s)', color='#8c564b')
    plt.xlabel('Epoch')
    plt.ylabel('Seconds')
    plt.title(f'Loader Timing ({mode})')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_prefix.with_name(out_prefix.name + f'_timing_{mode}.png'), dpi=200)
    plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--log', required=True, help='训练日志文件路径')
    parser.add_argument('--out', default='parsed_metrics', help='输出前缀 (无扩展名)')
    args = parser.parse_args()
    log_path = Path(args.log)
    # 处理输出前缀：既可给文件前缀，也可给目录
    out_arg = args.out
    raw_path = Path(out_arg)
    if out_arg.endswith('/') or (raw_path.exists() and raw_path.is_dir()):
        # 作为目录 -> 在里面用固定基名前缀 metrics
        raw_path.mkdir(parents=True, exist_ok=True)
        out_prefix = raw_path / 'metrics'
    else:
        # 作为文件前缀 -> 创建父目录
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        out_prefix = raw_path

    df_mean, df_last = parse_log(log_path)
    df_mean.to_csv(out_prefix.with_name(out_prefix.name + '_mean.csv'), index=False)
    df_last.to_csv(out_prefix.with_name(out_prefix.name + '_last.csv'), index=False)

    if not df_mean.empty:
        plot_metrics(df_mean, out_prefix, mode='mean')
    if not df_last.empty:
        plot_metrics(df_last, out_prefix, mode='last')

    print('完成:')
    print('  平均指标 CSV:', out_prefix.with_name(out_prefix.name + '_mean.csv'))
    print('  最后一次指标 CSV:', out_prefix.with_name(out_prefix.name + '_last.csv'))
    print('  已生成对应 PNG 图像')

if __name__ == '__main__':
    main()

    # python plot_log.py --log /mnt/hdd2/Projects_dai/Projects_dai/RAPNBench/surgical_phase_recognition/benmarking_algorithms/SVTAS/output/MobileNetV2TSM_MemoryTCN_RAPN_split5/SVTAS.log --out /mnt/hdd2/Projects_dai/Projects_dai/RAPNBench/surgical_phase_recognition/benmarking_algorithms/SVTAS/output/MobileNetV2TSM_MemoryTCN_RAPN_split5