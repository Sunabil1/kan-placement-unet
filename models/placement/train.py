# python train.py --no_kan



import argparse
import os
from collections import OrderedDict
from glob import glob
import random
import numpy as np
import torch
from contextlib import nullcontext
from contextlib import nullcontext
from contextlib import nullcontext
from contextlib import nullcontext
from contextlib import nullcontext
from contextlib import nullcontext
import torch.backends.cudnn as cudnn
from contextlib import nullcontext
from contextlib import nullcontext
from contextlib import nullcontext
from contextlib import nullcontext
from contextlib import nullcontext
from contextlib import nullcontext
import torch.nn as nn
from contextlib import nullcontext
from contextlib import nullcontext
from contextlib import nullcontext
from contextlib import nullcontext
from contextlib import nullcontext
from contextlib import nullcontext
import torch.optim as optim
from contextlib import nullcontext
from contextlib import nullcontext
from contextlib import nullcontext
from contextlib import nullcontext
from contextlib import nullcontext
from contextlib import nullcontext
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
from tqdm import tqdm
from torch.cuda.amp import autocast, GradScaler
import gc
import archs_org as archs
import losses
from dataset import Dataset
from metrics import iou_score
from utils import AverageMeter, str2bool
from sklearn.model_selection import train_test_split
import torch.nn.functional as F
from contextlib import nullcontext
from contextlib import nullcontext
from contextlib import nullcontext
from contextlib import nullcontext
from contextlib import nullcontext
from contextlib import nullcontext
import segmentation_models_pytorch as smp
import json
import cv2
from albumentations import Compose, Normalize, HorizontalFlip, RandomRotate90, Resize, HueSaturationValue, \
    RandomBrightnessContrast, ShiftScaleRotate
import yaml
import pandas as pd
import sys

# Optional: keep NASLib in path if you use it elsewhere
sys.path.append('NASLib')

ARCH_NAMES = archs.__all__
LOSS_NAMES = losses.__all__
LOSS_NAMES.append('BCEWithLogitsLoss')

NUM_CLASSES = 1  # binary (e.g., CVC polyps)


# ---------- CLI ----------
def list_type(s):
    return [int(a) for a in s.split(',')]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default=None)
    parser.add_argument('--epochs', default=400, type=int)
    parser.add_argument('-b', '--batch_size', default=4, type=int)
    parser.add_argument('--dataseed', default=2981, type=int)

    # Model
    parser.add_argument('--arch', '-a', metavar='ARCH', default='UKAN')
    parser.add_argument('--deep_supervision', default=False, type=str2bool)
    parser.add_argument('--input_channels', default=3, type=int)
    parser.add_argument('--num_classes', default=1, type=int)
    parser.add_argument('--input_w', default=512, type=int)
    parser.add_argument('--input_h', default=512, type=int)
    parser.add_argument('--input_list', type=list_type, default=[128, 160, 256])

    # Loss
    parser.add_argument('--loss', default='BCEDiceLoss', choices=LOSS_NAMES)

    # Dataset
    parser.add_argument('--dataset', default='glas')
    parser.add_argument('--data_dir', default='Dataset')
    parser.add_argument('--output_dir', default='outputs')

    # Optimizer
    parser.add_argument('--optimizer', default='Adam', choices=['Adam', 'SGD'])
    parser.add_argument('--lr', '--learning_rate', default=1e-3, type=float, dest='lr')
    parser.add_argument('--momentum', default=0.9, type=float)
    parser.add_argument('--weight_decay', default=1e-4, type=float)
    parser.add_argument('--nesterov', default=False, type=str2bool)
    parser.add_argument('--kan_lr', default=1e-2, type=float)
    parser.add_argument('--kan_weight_decay', default=1e-4, type=float)

    # Scheduler
    parser.add_argument('--scheduler', default='CosineAnnealingLR',
                        choices=['CosineAnnealingLR', 'ReduceLROnPlateau', 'MultiStepLR', 'ConstantLR'])
    parser.add_argument('--min_lr', default=1e-5, type=float)
    parser.add_argument('--factor', default=0.1, type=float)
    parser.add_argument('--early_stopping', default=-1, type=int)
    parser.add_argument('--num_workers', default=4, type=int)

    # KAN toggle
    parser.add_argument('--no_kan', action='store_true')
    parser.add_argument('--use_kan_encoder', default=True, type=str2bool, help='Use KAN in encoder')
    parser.add_argument('--use_kan_decoder', default=True, type=str2bool, help='Use KAN in decoder')
    parser.add_argument('--use_kan_bottleneck', default=True, type=str2bool, help='Use KAN in bottleneck')
    parser.add_argument('--use_kan_skip', default=False, type=str2bool, help='Use KAN in skip connections')
    parser.add_argument('--use_cbam', default=False, type=str2bool, help='Use CBAM attention')
    parser.add_argument('--deeper_kan', action='store_true', help='Use deeper KAN (2 KAN layers per block)')

    # NAS controls
    parser.add_argument('--search', default=True, type=str2bool, help='run NAS search before full training')
    parser.add_argument('--search_epochs', default=15, type=int)
    parser.add_argument('--search_candidates', default=32, type=int)
    parser.add_argument('--search_subset', default=0.6, type=float)
    parser.add_argument('--search_downscale', default=1, type=int)
    parser.add_argument('--score_mode', default='blend', choices=['iou', 'dice', 'blend'])

    # arch reuse
    parser.add_argument('--arch_json', type=str, default='', help='path to best arch json to reuse')

    # AMP + accumulation
    parser.add_argument('--amp', default=False, type=str2bool)
    parser.add_argument('--accum_steps', default=2, type=int)

    config = parser.parse_args()
    config = parser.parse_args()
    return config


# ---------- NAS helpers ----------
def build_model_from_arch(arch, config):
    # audit fix 2026-08-19: pass arch_config so grid_size/spline_order/dropout are
    # actually applied (explicit kwargs were silently dropped by UKAN **kwargs)
    # audit fix 2026-08-20: forward KAN placement flags so --no_kan/--use_kan_encoder/
    # --use_kan_decoder/--use_kan_bottleneck/--use_kan_skip/--deeper_kan actually reach
    # the model constructor (previously swallowed by UKAN **kwargs).
    return archs.UKAN(
        num_classes=config['num_classes'],
        input_channels=config['input_channels'],
        arch_config=arch,
        no_kan=config.get('no_kan', False),
        use_kan_encoder=config.get('use_kan_encoder', True),
        use_kan_decoder=config.get('use_kan_decoder', True),
        use_kan_bottleneck=config.get('use_kan_bottleneck', True),
        use_kan_skip=config.get('use_kan_skip', False),
        deeper_kan=config.get('deeper_kan', False),
    ).cuda()


def sample_arch():
    dims_choices = [
        [96, 96, 96],
        [128, 128, 128],
        [160, 160, 160],
        [192, 192, 192],
        [128, 160, 256],
        [256, 256, 256],
    ]
    return {
        'embed_dims': random.choice(dims_choices),
        'dropout': random.choice([0.0, 0.05, 0.1]),
        'no_kan': False,
        'grid_size': random.choice([3, 4, 5, 7, 9]),
        'spline_order': random.choice([3, 4, 5, 6, 7 , 8]),
    }


def quickfit_one(model, train_loader, val_loader, criterion, config, *, downscale_override=None, score_mode='blend'):
    opt = optim.Adam(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    sched = lr_scheduler.CosineAnnealingLR(opt, T_max=config['search_epochs'], eta_min=config['min_lr'])
    scaler = None
    best_score = -1.0
    model.train()

    def _maybe_downscale(x, y):
        local_ds = downscale_override if downscale_override is not None else config['search_downscale']
        if local_ds and local_ds > 1:
            x = x.to(torch.float32)
            y = y.to(torch.float32)
            if y.ndimension() == 3:
                y = y.unsqueeze(1)
            _, _, H, W = x.shape
            h = max(8, H // local_ds)
            w = max(8, W // local_ds)
            x = F.interpolate(x, size=(h, w), mode='bilinear', align_corners=False)
            y = F.interpolate(y, size=(h, w), mode='nearest')
            y = y.squeeze(1)
        return x, y

    for ep in range(config['search_epochs']):
        opt.zero_grad(set_to_none=True)
        for step, (x, y, _) in enumerate(train_loader):
            x = x.cuda(non_blocking=True)
            y = y.cuda(non_blocking=True)
            x, y = _maybe_downscale(x, y)
            if y.ndimension() == 3:
                y = y.unsqueeze(1)

            with nullcontext():
                out = model(x)
                loss = criterion(out, y) / config['accum_steps']

            loss.backward()
            if (step + 1) % config['accum_steps'] == 0:
                opt.step()
                pass
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()

        # score on val
        model.eval()
        iou_meter = AverageMeter()
        dice_meter = AverageMeter()
        with torch.no_grad():
            for x, y, _ in val_loader:
                x = x.cuda(non_blocking=True)
                y = y.cuda(non_blocking=True)
                x, y = _maybe_downscale(x, y)

                if (y.sum() == 0).item():
                    continue

                with nullcontext():
                    out = model(x)
                    iou, dice, _ = iou_score(out, y)

                iou_meter.update(iou.item(), x.size(0))
                dice_meter.update(dice.item(), x.size(0))

        if score_mode == 'iou':
            cur_score = iou_meter.avg
        elif score_mode == 'dice':
            cur_score = dice_meter.avg
        else:
            # cur_score = 0.5 * iou_meter.avg + 0.5 * dice_meter.avg
            cur_score = 0.4 * iou_meter.avg + 0.6 * dice_meter.avg
            # cur_score = 0.3 * iou_meter.avg + 0.7 * dice_meter.avg


        best_score = max(best_score, cur_score)
        model.train()
        torch.cuda.empty_cache()
        sched.step()

    return best_score


def make_subset(loader, fraction, seed, drop_last=False):
    dataset = loader.dataset
    n = len(dataset)
    k = max(1, int(n * fraction))
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=k, replace=False)
    subset = torch.utils.data.Subset(dataset, idx)
    return DataLoader(
        subset,
        batch_size=loader.batch_size,
        shuffle=True,
        num_workers=loader.num_workers,
        pin_memory=True,
        drop_last=drop_last
    )


def run_nas_search(config, train_loader, val_loader, criterion):
    sub_train = make_subset(train_loader, config['search_subset'], config['dataseed'], drop_last=True)
    sub_val = make_subset(val_loader, min(0.5, config['search_subset']), config['dataseed'] + 1, drop_last=False)

    cand_results = []
    for i in range(config['search_candidates']):
        arch = sample_arch()
        model = build_model_from_arch(arch, config)
        try:
            score = quickfit_one(
                model, sub_train, sub_val, criterion, config,
                downscale_override=config['search_downscale'],
                score_mode=config['score_mode']
            )
            print(f"[NAS] cand {i + 1}/{config['search_candidates']}: arch={arch} score={score:.4f}")
            cand_results.append((score, arch))
        finally:
            del model
            torch.cuda.empty_cache()
            gc.collect()

    cand_results.sort(key=lambda t: t[0], reverse=True)
    topk = cand_results[: min(5, len(cand_results))] #value of k
    best_score, best_arch = -1.0, None
    for j, (_, arch) in enumerate(topk, 1):
        model = build_model_from_arch(arch, config)
        try:
            score = quickfit_one(
                model, sub_train, sub_val, criterion, config,
                downscale_override=1,
                score_mode=config['score_mode']
            )
            print(f"[NAS-RERANK] {j}/{len(topk)} arch={arch} fullres_score={score:.4f}")
            if score > best_score:
                best_score, best_arch = score, arch
        finally:
            del model
            torch.cuda.empty_cache()
            gc.collect()

    print(f"[NAS] best_arch={best_arch}  score={best_score:.4f}")
    return best_arch


# ---------- training / validation ----------
def seed_torch(seed=1029):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def train_epoch(config, train_loader, model, criterion, optimizer):
    amp = bool(config.get('amp', True))
    accum_steps = int(config.get('accum_steps', 1))
    scaler = None

    avg_meters = {'loss': AverageMeter(), 'iou': AverageMeter(), 'dice': AverageMeter()}
    model.train()
    pbar = tqdm(total=len(train_loader))

    optimizer.zero_grad(set_to_none=True)
    for step, (inp, tgt, _) in enumerate(train_loader):
        inp = inp.cuda()
        tgt = tgt.cuda()

        with nullcontext():
            if config['deep_supervision']:
                outs = model(inp)
                loss = 0
                for out in outs:
                    loss += criterion(out, tgt) / accum_steps
                out_main = outs[-1]
            else:
                out_main = model(inp)
                loss = criterion(out_main, tgt) / accum_steps

            iou, dice, _ = iou_score(out_main, tgt)

        loss.backward()
        if (step + 1) % accum_steps == 0:
            optimizer.step()
            pass
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()

        avg_meters['loss'].update(loss.item() * accum_steps, inp.size(0))
        avg_meters['iou'].update(iou.item(), inp.size(0))
        avg_meters['dice'].update(dice.item(), inp.size(0))

        pbar.set_postfix({'loss': avg_meters['loss'].avg, 'iou': avg_meters['iou'].avg, 'dice': avg_meters['dice'].avg})
        pbar.update(1)

    pbar.close()
    return OrderedDict(
        [('loss', avg_meters['loss'].avg), ('iou', avg_meters['iou'].avg), ('dice', avg_meters['dice'].avg)])


@torch.no_grad()
def validate_epoch(config, val_loader, model, criterion):
    amp = bool(config.get('amp', True))
    avg_meters = {'loss': AverageMeter(), 'iou': AverageMeter(), 'dice': AverageMeter()}
    model.eval()
    pbar = tqdm(total=len(val_loader))
    for inp, tgt, _ in val_loader:
        inp = inp.cuda()
        tgt = tgt.cuda()

        with nullcontext():
            out_main = model(inp)
            loss = criterion(out_main, tgt)
            iou, dice, _ = iou_score(out_main, tgt)

        avg_meters['loss'].update(loss.item(), inp.size(0))
        avg_meters['iou'].update(iou.item(), inp.size(0))
        avg_meters['dice'].update(dice.item(), inp.size(0))

        pbar.set_postfix(
            OrderedDict(loss=avg_meters['loss'].avg, iou=avg_meters['iou'].avg, dice=avg_meters['dice'].avg))
        pbar.update(1)
    pbar.close()

    return OrderedDict(
        [('loss', avg_meters['loss'].avg), ('iou', avg_meters['iou'].avg), ('dice', avg_meters['dice'].avg)])


# ---------- main ----------
def main():
    cfg = vars(parse_args())

    # === Display and configure mode ===
    if cfg['no_kan']:
        print("🔧 Running WITHOUT KAN layers (standard linear version)")
        cfg['kan_lr'] = cfg['lr']  # neutralize KAN LR group
    else:
        print("🧠 Running WITH KAN layers (spline-based KAN version)")

    seed_torch(cfg['dataseed'])

    # === Automatic naming ===
    output_dir = cfg.get('output_dir')
    if cfg['name'] is None:
        tag = 'noKAN' if cfg['no_kan'] else 'KAN'
        ds_tag = 'wDS' if cfg['deep_supervision'] else 'woDS'
        cfg['name'] = f"{cfg['dataset']}_{cfg['arch']}_{tag}_{ds_tag}"

    exp_name = cfg['name']
    os.makedirs(f'{output_dir}/{exp_name}', exist_ok=True)
    writer = SummaryWriter(f'{output_dir}/{exp_name}')

    print('-' * 20)
    for k, v in cfg.items():
        print(f'{k}: {v}')
    print('-' * 20)

    with open(f'{output_dir}/{exp_name}/config.yml', 'w') as f:
        yaml.dump(cfg, f)

        # File extensions per dataset
    img_ext = '.png'
    mask_ext = '.png' if cfg['dataset'].lower() in ['glas', 'cvc'] else '_mask.png'

    # ============================================================
    # Predefined train / val / test split
    # ============================================================

    dataset_root = os.path.join(cfg['data_dir'], cfg['dataset'])

    train_img_dir = os.path.join(dataset_root, 'images', 'train')
    val_img_dir   = os.path.join(dataset_root, 'images', 'val')
    test_img_dir  = os.path.join(dataset_root, 'images', 'test')

    train_mask_dir = os.path.join(dataset_root, 'masks', 'train')
    val_mask_dir   = os.path.join(dataset_root, 'masks', 'val')
    test_mask_dir  = os.path.join(dataset_root, 'masks', 'test')

    pre_split = (
        os.path.isdir(train_img_dir) and os.path.isdir(val_img_dir) and os.path.isdir(test_img_dir)
        and os.path.isdir(train_mask_dir) and os.path.isdir(val_mask_dir) and os.path.isdir(test_mask_dir)
    )

    if pre_split:
        # Get image IDs from each predefined split
        train_img_paths = sorted(glob(os.path.join(train_img_dir, '*' + img_ext)))
        val_img_paths   = sorted(glob(os.path.join(val_img_dir, '*' + img_ext)))
        test_img_paths  = sorted(glob(os.path.join(test_img_dir, '*' + img_ext)))

        train_ids = [
            os.path.splitext(os.path.basename(p))[0]
            for p in train_img_paths
        ]

        val_ids = [
            os.path.splitext(os.path.basename(p))[0]
            for p in val_img_paths
        ]

        test_ids = [
            os.path.splitext(os.path.basename(p))[0]
            for p in test_img_paths
        ]
    else:
        # Fallback: flat images/ folder — inline random split (legacy behavior)
        img_ids = sorted(glob(os.path.join(dataset_root, 'images', '*' + img_ext)))
        img_ids = [os.path.splitext(os.path.basename(p))[0] for p in img_ids]
        train_ids, val_ids = train_test_split(img_ids, test_size=0.2, random_state=cfg['dataseed'])
        test_ids = []

    print(f"🧪 Dataset: {cfg['dataset']}")
    print(f"🧪 Train samples: {len(train_ids)}")
    print(f"🧪 Val samples:   {len(val_ids)}")
    print(f"🧪 Test samples:  {len(test_ids)}")
    # Augmentations
    train_transform = Compose([
        RandomRotate90(p=0.5),
        HorizontalFlip(p=0.5),
        ShiftScaleRotate(shift_limit=0.03, scale_limit=0.10, rotate_limit=10, p=0.5,
                         border_mode=cv2.BORDER_REFLECT),
        HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.5),
        RandomBrightnessContrast(p=0.5),
        Resize(cfg['input_h'], cfg['input_w']),
        Normalize(),
    ])
    val_transform = Compose([
        Resize(cfg['input_h'], cfg['input_w']),
        Normalize(),
    ])

    # Datasets / loaders
    train_dataset = Dataset(
        img_ids=train_ids,
        img_dir=os.path.join(cfg['data_dir'], cfg['dataset'], 'images'),
        mask_dir=os.path.join(cfg['data_dir'], cfg['dataset'], 'masks'),
        img_ext=img_ext, mask_ext=mask_ext, num_classes=cfg['num_classes'],
        transform=train_transform
    )
    val_dataset = Dataset(
        img_ids=val_ids,
        img_dir=os.path.join(cfg['data_dir'], cfg['dataset'], 'images'),
        mask_dir=os.path.join(cfg['data_dir'], cfg['dataset'], 'masks'),
        img_ext=img_ext, mask_ext=mask_ext, num_classes=cfg['num_classes'],
        transform=val_transform
    )

    train_loader = DataLoader(train_dataset, batch_size=cfg['batch_size'], shuffle=True,
                              num_workers=cfg['num_workers'], drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg['batch_size'], shuffle=False,
                            num_workers=cfg['num_workers'], drop_last=False)

    print(f"🧪 Final train samples: {len(train_dataset)}")
    print(f"🧪 Final val samples:   {len(val_dataset)}")

    # Loss
    if cfg['loss'] == 'BCEWithLogitsLoss':
        criterion = nn.BCEWithLogitsLoss().cuda()
    else:
        criterion = losses.__dict__[cfg['loss']]().cuda()

    cudnn.benchmark = True

    # === NAS Search or reuse architecture ===
    if cfg['search']:
        best_arch = run_nas_search(cfg, train_loader, val_loader, criterion)
        with open(f"{output_dir}/{exp_name}/best_arch.json", "w") as f:
            json.dump(best_arch, f, indent=2)
    elif cfg['arch_json']:
        with open(cfg['arch_json'], 'r') as f:
            best_arch = json.load(f)
    else:
        best_arch = {'embed_dims': [96, 96, 96], 'dropout': 0.1,
                     'no_kan': cfg['no_kan'], 'grid_size': 5, 'spline_order': 3}

    print("Loading model with best arch:", best_arch)
    model = build_model_from_arch(best_arch, cfg)

    # === Separate KAN vs non-KAN parameters for optimizer groups ===
    kan_params, base_params = [], []
    kan_param_ids = set()

    for m in model.modules():
        cls = m.__class__.__name__.lower()
        if any(tag in cls for tag in ['kan', 'spline']):
            for p in m.parameters(recurse=False):
                if p.requires_grad:
                    kan_params.append(p)
                    kan_param_ids.add(id(p))

    for p in model.parameters():
        if p.requires_grad and id(p) not in kan_param_ids:
            base_params.append(p)

    print(f"[LR groups] base={len(base_params)}  kan={len(kan_params)}")

    param_groups = [
        {'params': base_params, 'lr': cfg['lr'], 'weight_decay': cfg['weight_decay']}
    ]

    # Only add KAN group if KAN layers exist
    if len(kan_params) > 0:
        param_groups.append({'params': kan_params, 'lr': cfg['kan_lr'], 'weight_decay': cfg['kan_weight_decay']})

    # === Optimizer ===
    if cfg['optimizer'] == 'Adam':
        optimizer = optim.Adam(param_groups)
    elif cfg['optimizer'] == 'SGD':
        optimizer = optim.SGD(param_groups, lr=cfg['lr'], momentum=cfg['momentum'],
                              nesterov=cfg['nesterov'], weight_decay=cfg['weight_decay'])
    else:
        raise NotImplementedError

    # === Scheduler ===
    if cfg['scheduler'] == 'CosineAnnealingLR':
        scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg['epochs'], eta_min=cfg['min_lr'])
    elif cfg['scheduler'] == 'ReduceLROnPlateau':
        scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, factor=cfg['factor'], patience=5,
                                                   verbose=1, min_lr=cfg['min_lr'])
    elif cfg['scheduler'] == 'MultiStepLR':
        scheduler = lr_scheduler.MultiStepLR(optimizer, milestones=[int(e) for e in cfg['milestones'].split(',')],
                                             gamma=cfg['gamma'])
    elif cfg['scheduler'] == 'ConstantLR':
        scheduler = None
    else:
        raise NotImplementedError

    # === Training setup ===
    log = OrderedDict(
        [('epoch', []), ('lr', []), ('loss', []), ('iou', []),
         ('val_loss', []), ('val_iou', []), ('val_dice', [])])

    best_iou, best_dice, trigger = 0.0, 0.0, 0

    for epoch in range(cfg['epochs']):
        print(f"\nEpoch [{epoch + 1}/{cfg['epochs']}]")

        train_log = train_epoch(cfg, train_loader, model, criterion, optimizer)
        val_log = validate_epoch(cfg, val_loader, model, criterion)

        if cfg['scheduler'] == 'CosineAnnealingLR':
            scheduler.step()
        elif cfg['scheduler'] == 'ReduceLROnPlateau':
            scheduler.step(val_log['loss'])

        print('Train Loss %.4f | IoU %.4f || Val Loss %.4f | Val IoU %.4f | Val Dice %.4f' %
              (train_log['loss'], train_log['iou'], val_log['loss'], val_log['iou'], val_log['dice']))

        log['epoch'].append(epoch)
        log['lr'].append(cfg['lr'])
        log['loss'].append(train_log['loss'])
        log['iou'].append(train_log['iou'])
        log['val_loss'].append(val_log['loss'])
        log['val_iou'].append(val_log['iou'])
        log['val_dice'].append(val_log['dice'])

        pd.DataFrame(log).to_csv(f'{output_dir}/{exp_name}/log.csv', index=False)

        writer.add_scalar('train/loss', train_log['loss'], epoch)
        writer.add_scalar('train/iou', train_log['iou'], epoch)
        writer.add_scalar('val/loss', val_log['loss'], epoch)
        writer.add_scalar('val/iou', val_log['iou'], epoch)
        writer.add_scalar('val/dice', val_log['dice'], epoch)
        writer.add_scalar('val/best_iou_value', best_iou, epoch)
        writer.add_scalar('val/best_dice_value', best_dice, epoch)

        trigger += 1
        if val_log['iou'] > best_iou:
            torch.save(model.state_dict(), f'{output_dir}/{exp_name}/model.pth')
            best_iou, best_dice = val_log['iou'], val_log['dice']
            print("✅ Saved new best model")
            print('Best IoU: %.4f | Best Dice: %.4f' % (best_iou, best_dice))
            trigger = 0

        if cfg['early_stopping'] >= 0 and trigger >= cfg['early_stopping']:
            print("⏹️ Early stopping triggered")
            break

        torch.cuda.empty_cache()

    # === Save final best metrics and architecture ===
    best_params = {'best_arch': best_arch, 'iou': f"{best_iou:.5f}", 'dice': f"{best_dice:.5f}"}
    with open(f'{output_dir}/{exp_name}/best_params_and_score.json', 'w') as jf:
        json.dump(best_params, jf, indent=4)
    print("💾 Saved best_params_and_score.json")


if __name__ == '__main__':
    main()




