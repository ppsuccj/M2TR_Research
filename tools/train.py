import pprint
import os

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import M2TR.utils.checkpoint as cu
import M2TR.utils.distributed as du
import M2TR.utils.logging as logging
from M2TR.utils.build_helper import (
    build_dataloader,
    build_dataset,
    build_loss_fun,
    build_model,
)
from M2TR.utils.meters import EpochTimer, MetricLogger, SmoothedValue
from M2TR.utils.optimizer import build_optimizer
from M2TR.utils.scheduler import build_scheduler
from tools.test import perform_test

logger = logging.get_logger(__name__)

def rand_bbox(size, lam):
    W = size[2]
    H = size[3]
    cut_rat = np.sqrt(1. - lam)
    cut_w = np.int64(W * cut_rat)
    cut_h = np.int64(H * cut_rat)

    cx = np.random.randint(W)
    cy = np.random.randint(H)

    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)
    return bbx1, bby1, bbx2, bby2

def save_best_checkpoint(model, optimizer, scheduler, epoch, best_auc, cfg):
    path_to_job = cfg['TRAIN']['CHECKPOINT_SAVE_PATH']
    if not du.is_master_proc(cfg['NUM_GPUS'] * cfg['NUM_SHARDS']):
        return None

    checkpoint_dir = cu.get_checkpoint_dir(path_to_job)
    os.makedirs(checkpoint_dir, exist_ok=True)

    sd = (
        model.module.state_dict() if cfg['NUM_GPUS'] > 1 else model.state_dict()
    )
    normalized_sd = cu.sub_to_normal_bn(sd)

    checkpoint = {
        "epoch": epoch,
        "best_auc": best_auc,
        "model_state": normalized_sd,
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "cfg": cfg,
    }

    best_path = os.path.join(checkpoint_dir, 'best_final.pyth')
    torch.save(checkpoint, best_path)
    return best_path

def train_epoch(
    train_loader, model, criterion, optimizer, cfg, cur_epoch, cur_iter, writer
):
    model.train()
    train_meter = MetricLogger(delimiter="  ")
    train_meter.add_meter('lr', SmoothedValue(window_size=1, fmt='{value:.8f}'))
    log_step = cfg['TRAIN']['LOG_STEP'] if 'LOG_STEP' in cfg['TRAIN'] else 1000
    pbar = tqdm(
        train_loader,
        total=len(train_loader),
        desc='Train Epoch {}'.format(cur_epoch),
        leave=False,
        mininterval=0.5,
        dynamic_ncols=True,
        disable=not du.is_master_proc(du.get_world_size()),
    )

    for step_in_epoch, samples in enumerate(pbar, start=1):
        samples = dict(
            zip(
                samples,
                map(
                    lambda sample: sample.cuda(non_blocking=True),
                    samples.values(),
                ),
            )
        )

        # --- 新增 CutMix 逻辑 ---
        r = np.random.rand(1)
        do_cutmix = False
        if r < 0.5:
            do_cutmix = True
            lam = np.random.beta(1.0, 1.0)
            rand_index = torch.randperm(samples['img'].size(0)).cuda()
            
            bbx1, bby1, bbx2, bby2 = rand_bbox(samples['img'].size(), lam)
            samples['img'][:, :, bbx1:bbx2, bby1:bby2] = samples['img'][rand_index, :, bbx1:bbx2, bby1:bby2]
            
            # 如果也有 mask 提供给 decoder 训练，可以一并混切
            if 'mask' in samples and samples['mask'] is not None:
                if samples['mask'].dim() >= 3:
                    samples['mask'][..., bbx1:bbx2, bby1:bby2] = samples['mask'][rand_index, ..., bbx1:bbx2, bby1:bby2]

            lam = 1.0 - ((bbx2 - bbx1) * (bby2 - bby1) / (samples['img'].size(-1) * samples['img'].size(-2)))

        with torch.amp.autocast(device_type='cuda', enabled=cfg['AMP_ENABLE']):
            outputs = model(samples)
            if do_cutmix:
                loss_a = criterion(outputs, samples)
                
                # 交换 label 以计算另一半损失
                tmp_bin_label = samples['bin_label'].clone()
                samples['bin_label'] = samples['bin_label'][rand_index]
                if 'bin_label_onehot' in samples:
                    tmp_onehot = samples['bin_label_onehot'].clone()
                    samples['bin_label_onehot'] = samples['bin_label_onehot'][rand_index]
                
                loss_b = criterion(outputs, samples)
                loss = loss_a * lam + loss_b * (1. - lam)
                
                # 恢复原状，避免影响其他操作
                samples['bin_label'] = tmp_bin_label
                if 'bin_label_onehot' in samples:
                    samples['bin_label_onehot'] = tmp_onehot
            else:
                loss = criterion(outputs, samples)

        loss_value = loss.item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        torch.cuda.synchronize()

        cur_iter = cur_iter + 1

        if 'CLIP_GRAD_L2NORM' in cfg['TRAIN']:  # TODO
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg['TRAIN']['CLIP_GRAD_L2NORM']
            )

        train_meter.update(loss=loss_value)
        train_meter.update(lr=optimizer.param_groups[0]["lr"])

        if du.is_master_proc(du.get_world_size()) and step_in_epoch % log_step == 0:
            pbar.set_postfix(
                loss='{:.4f}'.format(loss_value),
                lr='{:.6f}'.format(optimizer.param_groups[0]["lr"]),
                refresh=False,
            )

        if cur_iter % log_step == 0:
            if writer:
                writer.add_scalar('train loss', loss_value, global_step=cur_iter)
                writer.add_scalar(
                    'lr', optimizer.param_groups[0]["lr"], global_step=cur_iter
                )
            logger.info(
                'Train step {} (epoch step {}): loss {:.4f}, lr {:.8f}'.format(
                    cur_iter,
                    step_in_epoch,
                    loss_value,
                    optimizer.param_groups[0]["lr"],
                )
            )

    train_meter.synchronize_between_processes()
    logger.info("Averaged stats:" + str(train_meter))
    return {
        k: meter.global_avg for k, meter in train_meter.meters.items()
    }, cur_iter

def train(
    local_rank, num_proc, init_method, shard_id, num_shards, backend, cfg
):
    world_size = num_proc * num_shards
    rank = shard_id * num_proc + local_rank
    torch.distributed.init_process_group(
        backend=backend,
        init_method=init_method,
        world_size=world_size,
        rank=rank,
    )
    torch.cuda.set_device(local_rank)
    du.init_distributed_training(cfg)
    np.random.seed(cfg['RNG_SEED'])
    torch.manual_seed(cfg['RNG_SEED'])

    logging.setup_logging(cfg)
    logger.info(pprint.pformat(cfg))
    if du.is_master_proc(du.get_world_size()):
        writer = SummaryWriter(cfg['LOG_FILE_PATH'])
    else:
        writer = None

    model = build_model(cfg)
    optimizer = build_optimizer(model.parameters(), cfg)
    scheduler, _ = build_scheduler(optimizer, cfg)  # TODO _?
    loss_fun = build_loss_fun(cfg)
    train_dataset = build_dataset('train', cfg)
    train_loader = build_dataloader(train_dataset, 'train', cfg)
    val_dataset = build_dataset('val', cfg)
    val_loader = build_dataloader(val_dataset, 'val', cfg)

    start_epoch = cu.load_train_checkpoint(model, optimizer, scheduler, cfg)

    logger.info("Start epoch: {}".format(start_epoch + 1))
    epoch_timer = EpochTimer()
    best_auc = -1.0
    best_epoch = -1

    cur_iter = 0

    for cur_epoch in range(start_epoch, cfg['TRAIN']['MAX_EPOCH']):
        logger.info('========================================================')
        if hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(cur_epoch)
        if hasattr(val_loader.sampler, 'set_epoch'):
            val_loader.sampler.set_epoch(cur_epoch)
        epoch_timer.epoch_tic()
        _, cur_iter = train_epoch(
            train_loader,
            model,
            loss_fun,
            optimizer,
            cfg,
            cur_epoch,
            cur_iter,
            writer,
        )
        epoch_timer.epoch_toc()
        val_stats = perform_test(
            val_loader, model, cfg, cur_epoch, writer, mode='Val'
        )
        val_auc = val_stats.get('auc', -1.0)
        if val_auc > best_auc:
            best_auc = val_auc
            best_epoch = cur_epoch
            best_path = save_best_checkpoint(
                model, optimizer, scheduler, cur_epoch, best_auc, cfg
            )
            logger.info(
                'New best checkpoint at epoch {} with Val AUC {:.4f}: {}'.format(
                    cur_epoch,
                    best_auc,
                    best_path,
                )
            )
        logger.info(
            f"Epoch {cur_epoch} takes {epoch_timer.last_epoch_time():.2f}s. Epochs "
            f"from {start_epoch} to {cur_epoch} take "
            f"{epoch_timer.avg_epoch_time():.2f}s in average and "
            f"{epoch_timer.median_epoch_time():.2f}s in median."
        )
        logger.info(
            f"For epoch {cur_epoch}, each iteraction takes "
            f"{epoch_timer.last_epoch_time()/len(train_loader):.2f}s in average. "
            f"From epoch {start_epoch} to {cur_epoch}, each iteraction takes "
            f"{epoch_timer.avg_epoch_time()/len(train_loader):.2f}s in average."
        )

        scheduler.step(cur_epoch)

        if cfg['TRAIN'].get('CHECKPOINT_PERIOD', 0) > 0:
            is_checkp_epoch = cu.is_checkpoint_epoch(cfg, cur_epoch)
            if is_checkp_epoch:
                cu.save_checkpoint(model, optimizer, scheduler, cur_epoch, cfg)

    if writer:
        writer.flush()
        writer.close()

    logger.info(
        'Best Val AUC {:.4f} at epoch {}, saved at {}'.format(
            best_auc,
            best_epoch,
            os.path.join(cu.get_checkpoint_dir(cfg['TRAIN']['CHECKPOINT_SAVE_PATH']), 'best_final.pyth'),
        )
    )

    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
