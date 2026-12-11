"""
Unified Campaign Training Script for IEEE Sensors Journal Phase 5
Supports:
  - Datasets: cvc (100 ep), busi (400 ep, multi-mask bitwise-OR union), glas (400 ep)
  - Architectures: NoKAN, BottleneckKAN, EncoderKAN, DecoderKAN, SkipKAN,
                   EncoderDecoderKAN, FullKAN, DeeperKAN, LinearControl (H=1171)
  - Seeds: 2981, 1187, 6147
  - Frozen protocol: 512x512, batch_size=4, accum_steps=2 (eff=8), BCEDiceLoss,
                     Adam (lr=1e-3, kan_lr=1e-2 for KAN layers, wd=1e-4),
                     CosineAnnealingLR(T_max=epochs, eta_min=1e-5), max_val_iou selection.
"""

import os
import sys
import time
import csv
import json
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
import cv2
from albumentations import (
    Compose, Normalize, HorizontalFlip, RandomRotate90, Resize,
    HueSaturationValue, RandomBrightnessContrast, ShiftScaleRotate
)

from pathlib import Path
REPOSITORY = Path(__file__).resolve().parents[2]
PROJECT_ROOT = str(Path(os.environ.get("KAN_DATA_ROOT", str(REPOSITORY / "data"))).expanduser().resolve())
sys.path.insert(0, str(REPOSITORY / "models" / "placement"))
import archs_org as archs
import losses
from metrics import iou_score
from utils import AverageMeter


class MatchedLinearBlock(nn.Module):
    """Capacity-matched linear bottleneck block (H=1171, 0 B-splines)."""
    def __init__(self, dim=256, hidden=1171):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.act1 = nn.GELU()
        self.fc2 = nn.Linear(hidden, hidden)
        self.act2 = nn.GELU()
        self.fc3 = nn.Linear(hidden, dim)
        self.norm_out = nn.LayerNorm(dim)

    def forward(self, x, H, W):
        res = x
        x = self.norm(x)
        x = self.fc3(self.act2(self.fc2(self.act1(self.fc1(x)))))
        return res + self.norm_out(x)


EXPECTED_PARAMS = {
    "NoKAN": 5991265,
    "BottleneckKAN": 7759969,
    "EncoderKAN": 7759969,
    "DecoderKAN": 9528673,
    "SkipKAN": 10100129,
    "EncoderDecoderKAN": 11297377,
    "FullKAN": 13066081,
    "DeeperKAN": 20969313,
    "LinearControl": 7758576,
}


def build_model(arch_name, arch_cfg, device):
    kwargs = dict(num_classes=1, input_channels=3, arch_config=arch_cfg)
    if arch_name == "NoKAN":
        model = archs.UKAN(**kwargs, no_kan=True, use_kan_encoder=False, use_kan_decoder=False, use_kan_bottleneck=False, use_kan_skip=False)
    elif arch_name == "BottleneckKAN":
        model = archs.UKAN(**kwargs, no_kan=False, use_kan_encoder=False, use_kan_decoder=False, use_kan_bottleneck=True, use_kan_skip=False)
    elif arch_name == "EncoderKAN":
        model = archs.UKAN(**kwargs, no_kan=False, use_kan_encoder=True, use_kan_decoder=False, use_kan_bottleneck=False, use_kan_skip=False)
    elif arch_name == "DecoderKAN":
        model = archs.UKAN(**kwargs, no_kan=False, use_kan_encoder=False, use_kan_decoder=True, use_kan_bottleneck=False, use_kan_skip=False)
    elif arch_name == "SkipKAN":
        model = archs.UKAN(**kwargs, no_kan=False, use_kan_encoder=False, use_kan_decoder=False, use_kan_bottleneck=False, use_kan_skip=True)
    elif arch_name == "EncoderDecoderKAN":
        model = archs.UKAN(**kwargs, no_kan=False, use_kan_encoder=True, use_kan_decoder=True, use_kan_bottleneck=False, use_kan_skip=False)
    elif arch_name == "FullKAN":
        model = archs.UKAN(**kwargs, no_kan=False, use_kan_encoder=True, use_kan_decoder=True, use_kan_bottleneck=True, use_kan_skip=False)
    elif arch_name == "DeeperKAN":
        model = archs.UKAN(**kwargs, no_kan=False, use_kan_encoder=True, use_kan_decoder=True, use_kan_bottleneck=True, use_kan_skip=False, deeper_kan=True)
    elif arch_name == "LinearControl":
        model = archs.UKAN(**kwargs, no_kan=True, use_kan_encoder=False, use_kan_decoder=False, use_kan_bottleneck=False, use_kan_skip=False)
        model.block2 = nn.ModuleList([MatchedLinearBlock(dim=arch_cfg["embed_dims"][2], hidden=1171)])
    else:
        raise ValueError(f"Unsupported architecture: {arch_name}")

    model = model.to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable == EXPECTED_PARAMS[arch_name], f"{arch_name}: expected {EXPECTED_PARAMS[arch_name]}, got {trainable}"
    return model, trainable


class CampaignDataset(torch.utils.data.Dataset):
    """Unified dataset loader supporting CVC, BUSI (multi-mask bitwise-OR union), and GlaS."""
    def __init__(self, samples, transform=None):
        # samples: list of dicts {id, img_path, mask_paths}
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        img = cv2.imread(item["img_path"])
        if img is None:
            raise FileNotFoundError(f"Image not found: {item['img_path']}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        union_mask = None
        for mp in item["mask_paths"]:
            m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
            if m is None:
                raise FileNotFoundError(f"Mask not found: {mp}")
            m_bin = (m > 0).astype(np.uint8) * 255
            union_mask = m_bin if union_mask is None else np.maximum(union_mask, m_bin)

        if self.transform is not None:
            aug = self.transform(image=img, mask=union_mask)
            img = aug["image"]
            union_mask = aug["mask"]

        img = torch.from_numpy(img).permute(2, 0, 1).float()
        if union_mask.ndim == 2:
            mask = torch.from_numpy(union_mask).float().unsqueeze(0)
        else:
            mask = torch.from_numpy(union_mask).permute(2, 0, 1).float()
        mask = (mask > 0.5).float()
        return img, mask, {"img_id": item["id"]}


def load_dataset_samples(dataset_name, split_csv):
    with open(split_csv, "r") as f:
        rows = list(csv.DictReader(f))

    train_samples, val_samples, test_count = [], [], 0
    if dataset_name == "cvc":
        img_dir = os.path.join(PROJECT_ROOT, "inputs", "cvc", "images")
        mask_dir = os.path.join(PROJECT_ROOT, "inputs", "cvc", "masks")
        for r in rows:
            sf, ef = int(r["start_frame"]), int(r["end_frame"])
            sp = r["assigned_split"].upper()
            for fid in range(sf, ef + 1):
                sample = {"id": str(fid), "img_path": os.path.join(img_dir, f"{fid}.png"), "mask_paths": [os.path.join(mask_dir, f"{fid}.png")]}
                if sp == "TRAIN":
                    train_samples.append(sample)
                elif sp == "VAL":
                    val_samples.append(sample)
                elif sp == "TEST":
                    test_count += 1
    elif dataset_name == "busi":
        busi_raw = os.path.join(PROJECT_ROOT, "inputs", "busi_temp", "Dataset_BUSI_with_GT")
        for r in rows:
            sp = r["split"].lower()
            cat = r["category"]
            iid = r["image_id"]
            if sp == "test":
                test_count += 1
                continue
            sample = {
                "id": iid,
                "img_path": os.path.join(busi_raw, cat, iid),
                "mask_paths": [os.path.join(busi_raw, cat, m) for m in r["mask_files"].split(";")],
            }
            if sp == "train":
                train_samples.append(sample)
            elif sp == "val":
                val_samples.append(sample)
    elif dataset_name == "glas":
        glas_img = os.path.join(PROJECT_ROOT, "inputs", "glas", "images")
        glas_mask = os.path.join(PROJECT_ROOT, "inputs", "glas", "masks")
        for r in rows:
            sp = r["assigned_partition"].upper()
            iid = r["image_id"]
            if sp.startswith("TEST"):
                test_count += 1
                continue
            # Locate by image_id across historical subdirs (test_official_* already skipped above)
            img_p = next((os.path.join(glas_img, sub, f"{iid}.png") for sub in ["train", "val", "test"] if os.path.exists(os.path.join(glas_img, sub, f"{iid}.png"))), None)
            msk_p = next((os.path.join(glas_mask, sub, f"{iid}.png") for sub in ["train", "val", "test"] if os.path.exists(os.path.join(glas_mask, sub, f"{iid}.png"))), None)
            assert img_p and msk_p, f"Missing GlaS files for {iid}"
            sample = {"id": iid, "img_path": img_p, "mask_paths": [msk_p]}
            if sp == "TRAIN":
                train_samples.append(sample)
            elif sp == "VAL":
                val_samples.append(sample)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    tr_ids = {s["id"] for s in train_samples}
    va_ids = {s["id"] for s in val_samples}
    assert len(tr_ids & va_ids) == 0, "Train/Val ID overlap!"
    return train_samples, val_samples, test_count


def seed_everything(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


def train_one_epoch(model, dataloader, criterion, optimizer, accum_steps=2, device="cuda:0"):
    model.train()
    loss_m, iou_m, dice_m = AverageMeter(), AverageMeter(), AverageMeter()
    optimizer.zero_grad()
    for b_idx, (inputs, targets, _) in enumerate(dataloader):
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets) / accum_steps
        loss.backward()
        if (b_idx + 1) % accum_steps == 0 or (b_idx + 1) == len(dataloader):
            optimizer.step()
            optimizer.zero_grad()
        iou, dice, _ = iou_score(outputs, targets)
        bs = inputs.size(0)
        loss_m.update(loss.item() * accum_steps, bs)
        iou_m.update(iou, bs)
        dice_m.update(dice, bs)
    return loss_m.avg, iou_m.avg, dice_m.avg


@torch.no_grad()
def validate_one_epoch(model, dataloader, criterion, device="cuda:0"):
    model.eval()
    loss_m, iou_m, dice_m = AverageMeter(), AverageMeter(), AverageMeter()
    for inputs, targets, _ in dataloader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        iou, dice, _ = iou_score(outputs, targets)
        bs = inputs.size(0)
        loss_m.update(loss.item(), bs)
        iou_m.update(iou, bs)
        dice_m.update(dice, bs)
    return loss_m.avg, iou_m.avg, dice_m.avg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["cvc", "busi", "glas"])
    parser.add_argument("--arch", required=True, choices=list(EXPECTED_PARAMS.keys()))
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--val_batch_size", type=int, default=4)
    parser.add_argument("--accum_steps", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--kan_lr", type=float, default=1e-2)
    parser.add_argument("--min_lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--kan_weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--split_csv", type=str, required=True)
    parser.add_argument("--arch_json", type=str, required=True)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    seed_everything(args.seed)

    train_samples, val_samples, test_count = load_dataset_samples(args.dataset, args.split_csv)
    print(f"CAMPAIGN: {args.dataset.upper()} | {args.arch} | seed={args.seed} | epochs={args.epochs} | "
          f"train={len(train_samples)} | val={len(val_samples)} | test_sealed={test_count}")

    train_transform = Compose([
        RandomRotate90(p=0.5),
        HorizontalFlip(p=0.5),
        ShiftScaleRotate(shift_limit=0.03, scale_limit=0.10, rotate_limit=10, p=0.5, border_mode=cv2.BORDER_REFLECT),
        HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.5),
        RandomBrightnessContrast(p=0.5),
        Resize(512, 512),
        Normalize(),
    ])
    val_transform = Compose([Resize(512, 512), Normalize()])

    train_ds = CampaignDataset(train_samples, transform=train_transform)
    val_ds = CampaignDataset(val_samples, transform=val_transform)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.val_batch_size, shuffle=False, num_workers=2, pin_memory=True, drop_last=False)

    with open(args.arch_json, "r") as f:
        arch_cfg = json.load(f)
    model, trainable = build_model(args.arch, arch_cfg, args.device)

    kan_params, base_params, kan_ids = [], [], set()
    for m in model.modules():
        if any(tag in m.__class__.__name__.lower() for tag in ["kan", "spline"]):
            for p in m.parameters(recurse=False):
                if p.requires_grad:
                    kan_params.append(p)
                    kan_ids.add(id(p))
    for p in model.parameters():
        if p.requires_grad and id(p) not in kan_ids:
            base_params.append(p)

    param_groups = [{"params": base_params, "lr": args.lr, "weight_decay": args.weight_decay}]
    if kan_params:
        param_groups.append({"params": kan_params, "lr": args.kan_lr, "weight_decay": args.kan_weight_decay})

    criterion = losses.BCEDiceLoss().to(args.device)
    optimizer = optim.Adam(param_groups)
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_lr)

    if args.dry_run:
        img0, msk0, _ = train_ds[0]
        print(f"DRY_RUN_OK: {args.dataset}/{args.arch} params={trainable:,} kan_tensors={len(kan_params)} sample_shape={tuple(img0.shape)}")
        return

    log_csv = os.path.join(args.output_dir, "training_log.csv")
    with open(log_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "train_iou", "train_dice", "val_loss", "val_iou", "val_dice",
                    "lr_base", "lr_kan", "epoch_duration_sec", "peak_vram_gb", "checkpoint_saved"])
        f.flush()

        best_val_iou, best_epoch = -1.0, -1
        t_start = time.time()
        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            torch.cuda.reset_peak_memory_stats(args.device)
            tr_l, tr_i, tr_d = train_one_epoch(model, train_loader, criterion, optimizer, args.accum_steps, args.device)
            va_l, va_i, va_d = validate_one_epoch(model, val_loader, criterion, args.device)
            lrs = scheduler.get_last_lr()
            lr_b = lrs[0]
            lr_k = lrs[1] if len(lrs) > 1 else 0.0
            scheduler.step()
            dur = time.time() - t0
            vram = torch.cuda.max_memory_allocated(args.device) / (1024 ** 3)

            saved = False
            if va_i > best_val_iou:
                best_val_iou = va_i
                best_epoch = epoch
                saved = True
                torch.save(model.state_dict(), os.path.join(args.output_dir, "best_checkpoint.pth"))

            w.writerow([epoch, f"{tr_l:.5f}", f"{tr_i:.5f}", f"{tr_d:.5f}",
                        f"{va_l:.5f}", f"{va_i:.5f}", f"{va_d:.5f}",
                        f"{lr_b:.6f}", f"{lr_k:.6f}", f"{dur:.2f}", f"{vram:.3f}", "BEST" if saved else "NO"])
            f.flush()
            flag = " [*BEST*]" if saved else ""
            print(f"Epoch [{epoch:03d}/{args.epochs:03d}] TrL={tr_l:.4f} IoU={tr_i:.4f} || VaL={va_l:.4f} IoU={va_i:.4f} Dice={va_d:.4f} | {dur:5.1f}s | {vram:4.2f}GB{flag}", flush=True)

    torch.save(model.state_dict(), os.path.join(args.output_dir, "final_checkpoint.pth"))
    total_h = (time.time() - t_start) / 3600
    print(f"TRAINING COMPLETED SUCCESSFULLY! Time={total_h:.2f}h | Best Val IoU={best_val_iou*100:.2f}% @ Ep {best_epoch}")


if __name__ == "__main__":
    main()
