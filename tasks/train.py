'''
Author: Thyssen Wen
Date: 2022-03-21 11:12:50
LastEditors  : Thyssen Wen
LastEditTime : 2022-07-16 09:57:03
Description: train script api
FilePath     : /ETESVS/tasks/train.py
'''
import copy
import os.path as osp
import time

import torch
import torch.distributed as dist
from utils.logger import get_logger, log_epoch, tenorboard_log_epoch
from utils.save_load import mkdir
from utils.recorder import build_recod
import model.builder as model_builder
import loader.builder as dataset_builder
import optimizer.builder as optimizer_builder

import metric.builder as metric_builder
from .runner import Runner


def _ensure_backbone_requires_grad(model, logger):
    """Force backbone parameters to require gradients and report any changes."""
    try:
        module = model.module if hasattr(model, "module") else model
        backbone = getattr(module, "backbone", None)
        if backbone is None:
            if logger:
                logger.info("[BACKBONE] No backbone attribute detected; skipping unfreeze step.")
            return
        unfrozen = 0
        total = 0
        for name, param in backbone.named_parameters():
            total += 1
            if param.requires_grad is False:
                param.requires_grad = True
                unfrozen += 1
        if logger:
            logger.info(f"[BACKBONE] Ensured gradients for backbone params (total={total}, reenabled={unfrozen}).")
    except Exception as exc:
        if logger:
            logger.info(f"[BACKBONE] Failed to ensure gradients: {exc}")

try:
    from apex import amp
    from apex.parallel import convert_syncbn_model
    from apex.parallel import DistributedDataParallel as DDP
except:
    pass

def train(cfg,
          args,
          local_rank,
          nprocs,
          use_amp=False,
          weights=None,
          validate=True,):
    """Train model entry
    """
    
    logger = get_logger("SVTAS")
    if args.use_tensorboard and local_rank <= 0:
        tensorboard_writer = get_logger("SVTAS", tensorboard=args.use_tensorboard)
    temporal_clip_batch_size = cfg.DATASET.get('temporal_clip_batch_size', 3)
    video_batch_size = cfg.DATASET.get('video_batch_size', 8)
    weight_decay = cfg.OPTIMIZER.get('weight_decay', 1e-4)

    # default num worker: 0, which means no subprocess will be created
    num_workers = cfg.DATASET.get('num_workers', 0)
    model_name = cfg.model_name
    output_dir = cfg.get("output_dir", f"./output/{model_name}")
    mkdir(output_dir)

    # wheather use amp
    if use_amp is True:
        logger.info("use amp")
        amp.register_float_function(torch.nn, 'ReLU6')
        
    if local_rank < 0:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # 1.construct model
        model = model_builder.build_model(cfg.MODEL).cuda()
        _ensure_backbone_requires_grad(model, logger)
        criterion = model_builder.build_loss(cfg.MODEL.loss).cuda()

        # 2. Construct solver.
        optimizer_cfg = cfg.OPTIMIZER
        optimizer_cfg['model'] = model
        optimizer = optimizer_builder.build_optimizer(optimizer_cfg)
        # grad to zeros
        optimizer.zero_grad()

        # wheather to use amp
        if use_amp is True:
            model, optimizer = amp.initialize(model, optimizer, opt_level="O1")
    else:
        torch.cuda.set_device(local_rank)
        torch.distributed.init_process_group(backend='nccl')
        # 1.construct model
        model = model_builder.build_model(cfg.MODEL).cuda(local_rank)
        _ensure_backbone_requires_grad(model, logger)
        criterion = model_builder.build_loss(cfg.MODEL.loss).cuda(local_rank)

        # 2. Construct solver.
        optimizer_cfg = cfg.OPTIMIZER
        optimizer_cfg['model'] = model
        optimizer = optimizer_builder.build_optimizer(optimizer_cfg)
        # grad to zeros
        optimizer.zero_grad()
    
        # wheather to use amp
        if use_amp is True:
            device = torch.device('cuda:{}'.format(local_rank))
            model = convert_syncbn_model(model).to(device)
            model, optimizer = amp.initialize(model, optimizer, opt_level="O1")
            model = DDP(model, delay_allreduce=True)
        else:
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])

    # 3. build metirc
    metric_cfg_train = copy.deepcopy(cfg.METRIC)
    metric_cfg_train['train_mode'] = True
    train_metric = metric_builder.build_metric(metric_cfg_train)

    metric_cfg_val = copy.deepcopy(cfg.METRIC)
    metric_cfg_val['train_mode'] = False

    # Resume
    # Priority 1: explicit resume_path if provided
    resume_path = cfg.get("resume_path", None)
    resume_epoch = cfg.get("resume_epoch", 0)
    if resume_path:
        if local_rank < 0:
            checkpoint = torch.load(resume_path)
        else:
            map_location = {'cuda:%d' % 0: 'cuda:%d' % local_rank}
            checkpoint = torch.load(resume_path, map_location=map_location)

        # Load model state
        if nprocs > 1:
            model.module.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint['model_state_dict'])

        # Load optimizer/amp if available
        if 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if use_amp is True and 'amp' in checkpoint:
            amp.load_state_dict(checkpoint['amp'])

        # Use epoch stored in checkpoint to skip earlier epochs
        start_epoch = checkpoint.get('epoch', 0)
        resume_epoch = start_epoch
        logger.info(f"| Resumed from resume_path: {resume_path} (ckpt epoch={start_epoch})")
    elif resume_epoch:
        # Priority 2: resume by epoch index from default output folder
        path_checkpoint = osp.join(output_dir,
                            model_name + f"_epoch_{resume_epoch:05d}" + ".pkl")

        if local_rank < 0:
            checkpoint = torch.load(path_checkpoint)
        else:
            # configure map_location properly
            map_location = {'cuda:%d' % 0: 'cuda:%d' % local_rank}
            checkpoint = torch.load(path_checkpoint, map_location=map_location)

        if nprocs > 1:
            model.module.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint['model_state_dict'])

        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        if use_amp is True and 'amp' in checkpoint:
            amp.load_state_dict(checkpoint['amp'])
        resume_epoch = start_epoch
    # 4. construct Pipeline
    train_Pipeline = dataset_builder.build_pipline(cfg.PIPELINE.train)
    val_Pipeline = dataset_builder.build_pipline(cfg.PIPELINE.test)
    scheduler_cfg = cfg.LRSCHEDULER
    scheduler_cfg['optimizer'] = optimizer
    scheduler = optimizer_builder.build_lr_scheduler(scheduler_cfg)

    # wheather batch train
    batch_train = False
    if cfg.COLLATE.name in ["BatchCompose"]:
        batch_train = True

    # 5. Construct Dataset
    sliding_concate_fn = dataset_builder.build_pipline(cfg.COLLATE)
    train_dataset_config = cfg.DATASET.train
    train_dataset_config['pipeline'] = train_Pipeline
    train_dataset_config['temporal_clip_batch_size'] = temporal_clip_batch_size
    train_dataset_config['video_batch_size'] = video_batch_size * nprocs
    train_dataset_config['local_rank'] = local_rank
    train_dataset_config['nprocs'] = nprocs
    # DataLoader kwargs from cfg (apply only when valid)
    dl_kwargs = {
        'batch_size': temporal_clip_batch_size,
        'num_workers': num_workers,
        'collate_fn': sliding_concate_fn,
        'pin_memory': cfg.DATASET.get('pin_memory', True),
        'timeout': int(cfg.DATASET.get('timeout', 0)),
    }
    # prefetch_factor and persistent_workers require num_workers > 0
    if num_workers and num_workers > 0:
        if 'prefetch_factor' in cfg.DATASET:
            dl_kwargs['prefetch_factor'] = int(cfg.DATASET.get('prefetch_factor', 2))
        if 'persistent_workers' in cfg.DATASET:
            dl_kwargs['persistent_workers'] = bool(cfg.DATASET.get('persistent_workers', False))

    train_dataloader = torch.utils.data.DataLoader(
        dataset_builder.build_dataset(train_dataset_config),
        **dl_kwargs
    )
    
    if validate:
        val_dataset_config = cfg.DATASET.test
        val_dataset_config['pipeline'] = val_Pipeline
        val_dataset_config['temporal_clip_batch_size'] = temporal_clip_batch_size
        val_dataset_config['video_batch_size'] = video_batch_size * nprocs
        val_dataset_config['local_rank'] = local_rank
        val_dataset_config['nprocs'] = nprocs
        # Validation DataLoader should mirror train loader perf settings
        val_dl_kwargs = {
            'batch_size': temporal_clip_batch_size,
            'num_workers': num_workers,
            'collate_fn': sliding_concate_fn,
            'pin_memory': cfg.DATASET.get('pin_memory', True),
            'timeout': int(cfg.DATASET.get('timeout', 0)),
        }
        if num_workers and num_workers > 0:
            if 'prefetch_factor' in cfg.DATASET:
                val_dl_kwargs['prefetch_factor'] = int(cfg.DATASET.get('prefetch_factor', 2))
            if 'persistent_workers' in cfg.DATASET:
                val_dl_kwargs['persistent_workers'] = bool(cfg.DATASET.get('persistent_workers', False))

        val_dataloader = torch.utils.data.DataLoader(
            dataset_builder.build_dataset(val_dataset_config),
            **val_dl_kwargs
        )

    # 6. Train Model
    record_dict = build_recod(cfg.MODEL.architecture, mode="train")

    # 7. Construct post precesing (separate instances for train/val to avoid state bleed)
    post_processing_train = model_builder.build_post_precessing(copy.deepcopy(cfg.POSTPRECESSING))

    # construct train runner
    runner = Runner(optimizer=optimizer,
                logger=logger,
                video_batch_size=video_batch_size,
                Metric=train_metric,
                record_dict=record_dict,
                cfg=cfg,
                model=model,
                criterion=criterion,
                post_processing=post_processing_train,
                use_amp=use_amp,
                nprocs=nprocs,
                local_rank=local_rank)
    best = 0.0
    for epoch in range(0, cfg.epochs):
        if epoch < resume_epoch:
            logger.info(
                f"| epoch: [{epoch+1}] <= resume_epoch: [{ resume_epoch}], continue... "
            )
            continue

        runner.epoch_init()

        # shuffle video data
        train_dataloader.dataset._viodeo_sample_shuffle()
        r_tic = time.time()
        for i, data in enumerate(train_dataloader):
            if batch_train is True:
                runner.run_one_batch(data=data, r_tic=r_tic, epoch=epoch)
            else:
                runner.run_one_iter(data=data, r_tic=r_tic, epoch=epoch)
            r_tic = time.time()
            
        if local_rank <= 0:
            # metric output
            runner.Metric.accumulate()
        
        if local_rank >= 0:
            torch.distributed.barrier()

        # update lr
        scheduler.step()
        ips = "avg_ips: {:.5f} instance/sec.".format(
            video_batch_size * record_dict["batch_time"].count /
            (record_dict["batch_time"].sum + 1e-10))
        log_epoch(record_dict, epoch + 1, "train", ips, logger)
        if args.use_tensorboard and local_rank <= 0:
            tenorboard_log_epoch(record_dict, epoch + 1, "train", writer=tensorboard_writer)

        def evaluate(best):
            record_dict = build_recod(cfg.MODEL.architecture, mode="validation")
            val_metric = metric_builder.build_metric(copy.deepcopy(metric_cfg_val))
            post_processing_val = model_builder.build_post_precessing(copy.deepcopy(cfg.POSTPRECESSING))
            runner = Runner(logger=logger,
                video_batch_size=video_batch_size,
                Metric=val_metric,
                record_dict=record_dict,
                cfg=cfg,
                model=model,
                criterion=criterion,
                post_processing=post_processing_val,
                use_amp=use_amp,
                nprocs=nprocs,
                local_rank=local_rank,
                runner_mode='validation')

            # model logger init
            runner.epoch_init()
            r_tic = time.time()
            for i, data in enumerate(val_dataloader):
                if batch_train is True:
                    runner.run_one_batch(data=data, r_tic=r_tic, epoch=epoch)
                else:
                    runner.run_one_iter(data=data, r_tic=r_tic, epoch=epoch)
                r_tic = time.time()

            best_flag = False
            if local_rank <= 0:
                # metric output
                Metric_dict = runner.Metric.accumulate()
                
                if Metric_dict["Acc"] > best:
                    best = Metric_dict["Acc"]
                    best_flag = True

            ips = "avg_ips: {:.5f} instance/sec.".format(
                video_batch_size * record_dict["batch_time"].count /
                (record_dict["batch_time"].sum + 1e-10))
            log_epoch(record_dict, epoch + 1, "val", ips, logger)
            if args.use_tensorboard and local_rank <= 0:
                tenorboard_log_epoch(record_dict, epoch + 1, "val", writer=tensorboard_writer)
            return best, best_flag

        # 5. Validation
        if validate and (epoch % cfg.get("val_interval", 1) == 0
                         or epoch == cfg.epochs - 1):
            with torch.no_grad():
                best, save_best_flag = evaluate(best)
            # save best
            if save_best_flag:
                if nprocs > 1:
                    model_weight_dict = model.module.state_dict()
                else:
                    model_weight_dict = model.state_dict()
                if use_amp is False:
                    checkpoint = {"model_state_dict": model_weight_dict,
                            "optimizer_state_dict": optimizer.state_dict(),
                            "epoch": epoch}
                else:
                    checkpoint = {"model_state_dict": model_weight_dict,
                            "optimizer_state_dict": optimizer.state_dict(),
                            "amp": amp.state_dict(),
                            "epoch": epoch}
                torch.save(checkpoint,
                    osp.join(output_dir, model_name + "_best.pkl"))
                logger.info(
                        f"Already save the best model (Acc){int(best * 10000) / 10000}"
                    )

        # 6. Save model and optimizer
        if epoch % cfg.get("save_interval", 1) == 0 or epoch == cfg.epochs - 1 and local_rank <= 0:
            if nprocs > 1:
                model_weight_dict = model.module.state_dict()
            else:
                model_weight_dict = model.state_dict()
            if use_amp is False:
                checkpoint = {"model_state_dict": model_weight_dict,
                        "optimizer_state_dict": optimizer.state_dict(),
                        "epoch": epoch}
            else:
                checkpoint = {"model_state_dict": model_weight_dict,
                        "optimizer_state_dict": optimizer.state_dict(),
                        "amp": amp.state_dict(),
                        "epoch": epoch}
            torch.save(
                checkpoint,
                osp.join(output_dir,
                         model_name + f"_epoch_{epoch + 1:05d}.pkl"))
        
        if local_rank >= 0:
            torch.distributed.barrier()      

    if local_rank >= 0:
        dist.destroy_process_group()

    logger.info(f'training {model_name} finished')