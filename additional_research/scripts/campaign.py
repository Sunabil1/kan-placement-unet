"""Controlled CVC training using the authenticated archive as an input."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import uuid

import cv2
import torch
import torch.nn.functional as F
import yaml
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT.parent
sys.path.insert(0, str(ARCHIVE / "publication_validation_phase5_final/training_scheduler"))
import train_campaign as prior
from binary_metrics import evaluate

HIST = Path(prior.PROJECT_ROOT)


def sha(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def build(name, device):
    cfg = dict(embed_dims=[256, 256, 256], dropout=0., grid_size=5,
               spline_order=3, no_kan=False)
    model, _ = prior.build_model("NoKAN" if name == "SpatialMatchedMLP" else name, cfg, "cpu")
    if name == "SpatialMatchedMLP":
        layer = model.block2[0].layer
        for site in ("fc1", "fc2", "fc3"):
            old = getattr(layer, site)
            width = old.in_features
            assert width == old.out_features == 256
            projection = nn.Sequential(nn.Linear(width, 1277), nn.GELU(), nn.Linear(1277, width))
            projection.apply(layer._init_weights)
            setattr(layer, site, projection)
    for module in model.modules():
        if isinstance(module, prior.archs.KANLinear):
            assert (module.grid_size, module.spline_order) == (5, 3)
            assert module.spline_weight.shape[-1] == 8
            assert module.grid.shape[-1] == 12
    return model.to(device)


def loss(logits, target):
    prob = logits.sigmoid().flatten(1)
    gt = target.flatten(1)
    dice = (2 * (prob * gt).sum(1) + 1e-5) / (prob.sum(1) + gt.sum(1) + 1e-5)
    return .5 * F.binary_cross_entropy_with_logits(logits, target) + 1 - dice.mean()


def get_samples(filename):
    rows = {}
    with (ROOT / "manifests/RUNTIME_DATASET_INVENTORY.csv").open() as handle:
        for row in csv.DictReader(handle):
            rows[int(row["frame"])] = row
    assigned = {role: [] for role in ("TRAIN", "VAL", "TEST")}
    with filename.open() as handle:
        for group in csv.DictReader(handle):
            for frame in range(int(group["start_frame"]), int(group["end_frame"]) + 1):
                row = rows[frame]
                assigned[group["assigned_split"]].append(dict(
                    id=str(frame), img_path=str(HIST / row["image"]), mask_paths=[str(HIST / row["mask"])],
                    group=group["sequence_id"]))
    return assigned


def verify_inputs():
    inventory = ROOT / "manifests/RUNTIME_DATASET_INVENTORY.csv"
    with inventory.open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 612
    for row in rows:
        for kind in ("image", "mask"):
            assert sha(HIST / row[kind]) == row[kind + "_sha256"], row[kind]
    print("Verified 1,224 runtime files against the archived digests.", flush=True)


def transform(train):
    p = prior
    augment = [
        p.RandomRotate90(p=.5), p.HorizontalFlip(p=.5),
        p.ShiftScaleRotate(shift_limit=.03, scale_limit=.1, rotate_limit=10,
                           p=.5, border_mode=cv2.BORDER_REFLECT),
        p.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=.5),
        p.RandomBrightnessContrast(p=.5),
    ] if train else []
    return p.Compose([*augment, p.Resize(512, 512), p.Normalize()])


def atomic_json(obj, path):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


def atomic_save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    rows = []
    for inputs, targets, meta in loader:
        logits, gt = model(inputs.to(device)), targets.to(device).bool()
        pred = logits.sigmoid() > .5
        inter = (pred & gt).sum((1, 2, 3))
        ps, gs = pred.sum((1, 2, 3)), gt.sum((1, 2, 3))
        union = ps + gs - inter
        rows.append(dict(id=meta["img_id"][0], loss=loss(logits, gt.float()).item(),
                         iou=torch.where(union > 0, inter.double()/union, 1.).item(),
                         dice=torch.where(ps+gs > 0, 2*inter.double()/(ps+gs), 1.).item()))
    return rows


def append_csv(path, rows):
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        if handle.tell() == 0:
            writer.writeheader()
        writer.writerows(rows)


def train(args, config):
    out = args.out
    out.mkdir(parents=True, exist_ok=args.resume)
    manifest = ROOT / "manifests" / config["partitions"][args.partition]
    settings = dict(config=config, manifest_sha256=sha(manifest), architecture=args.arch,
                    partition=args.partition, seed=args.seed, smoke=args.smoke, benchmark=args.benchmark,
                    source_hashes={p.name: sha(p) for p in Path(__file__).parent.glob("*.py")})
    settings_path = out / "settings.json"
    if args.resume:
        assert json.loads(settings_path.read_text()) == settings
    else:
        settings_path.write_text(json.dumps(settings, indent=2) + "\n")
    data = get_samples(manifest)
    if args.smoke and not args.benchmark:
        data["VAL"] = data["VAL"][:3]
    train_ds = prior.CampaignDataset(data["TRAIN"], transform(True))
    validation = prior.CampaignDataset(data["VAL"], transform(False))
    device = torch.device("cuda:0")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cv2.setNumThreads(0)
    torch.manual_seed(args.seed)
    model = build(args.arch, device)
    assert sum(p.numel() for p in model.parameters()) == {
        **prior.EXPECTED_PARAMS, "SpatialMatchedMLP": 7759960}[args.arch]
    opt = torch.optim.Adam(model.parameters(), lr=config["learning_rate"],
                           weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=config["epochs"], eta_min=config["minimum_learning_rate"])
    start, best, selected = 1, -1., None
    if args.resume:
        state = torch.load(out / "latest.pth", map_location="cpu")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start, best, selected = state["epoch"] + 1, state["best"], state["selected"]
        record = out / f"epoch_{state['epoch']:03}.json"
        if not record.exists():
            atomic_json(dict(summary=state["report"], validation=state["rows"]), record)
    n_epochs = (2 if args.resume else 1) if args.smoke else config["epochs"]
    batch = config["physical_batch_size"]
    accum = config["gradient_accumulation_steps"]
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                          cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                          scipy=__import__("scipy").__version__, start_epoch=start)), flush=True)
    for epoch in range(start, n_epochs + 1):
        tick = time.monotonic()
        epoch_seed = args.seed * 1000 + epoch
        random.seed(epoch_seed)
        prior.np.random.seed(epoch_seed)
        torch.manual_seed(epoch_seed)
        rng = torch.Generator().manual_seed(epoch_seed)
        loader = torch.utils.data.DataLoader(train_ds, batch_size=batch, shuffle=True,
                                             num_workers=2, generator=rng, pin_memory=True)
        model.train()
        opt.zero_grad(set_to_none=True)
        lr = opt.param_groups[0]["lr"]
        n_batches = min(5, len(loader)) if args.smoke and not args.benchmark else len(loader)
        n_samples = min(n_batches * batch, len(train_ds))
        total_loss = 0.
        torch.cuda.reset_peak_memory_stats()
        for step, (inputs, targets, _) in enumerate(loader):
            logits = model(inputs.to(device))
            value = loss(logits, targets.to(device))
            if not torch.isfinite(value):
                raise ValueError("Nonfinite training loss")
            window_start = (step // accum) * accum * batch
            window_images = min(accum * batch, n_samples - window_start)
            (value * (inputs.size(0) / window_images)).backward()
            total_loss += value.item() * inputs.size(0)
            if (step + 1) % accum == 0 or step + 1 == n_batches:
                opt.step()
                opt.zero_grad(set_to_none=True)
            if step + 1 == n_batches:
                break
        rows = validate(model, torch.utils.data.DataLoader(validation, batch_size=1), device)
        score = sum(r["iou"] for r in rows) / len(rows)
        if not all(all(prior.np.isfinite(r[k]) for k in ("iou", "dice", "loss")) for r in rows):
            raise ValueError("Nonfinite validation result")
        if score > best:
            best, selected = score, epoch
            atomic_save(model.state_dict(), out / f"best_epoch_{epoch:03}.pth")
        scheduler.step()
        report = dict(epoch=epoch, train_loss=total_loss/n_samples, val_iou=score,
                      val_dice=sum(r["dice"] for r in rows)/len(rows),
                      val_loss=sum(r["loss"] for r in rows)/len(rows), selected=selected, lr=lr,
                      seconds=time.monotonic()-tick, gpu_allocated=torch.cuda.max_memory_allocated(),
                      gpu_reserved=torch.cuda.max_memory_reserved(), batches=n_batches)
        atomic_save(dict(epoch=epoch, best=best, selected=selected, model=model.state_dict(),
                         optimizer=opt.state_dict(), scheduler=scheduler.state_dict(),
                         rows=rows, report=report), out / "latest.pth")
        atomic_json(dict(summary=report, validation=rows), out / f"epoch_{epoch:03}.json")
        for prior_best in out.glob("best_epoch_*.pth"):
            if prior_best.name != f"best_epoch_{selected:03}.pth":
                prior_best.unlink()
        print(json.dumps(report), flush=True)
    if not args.smoke:
        checkpoint = out / f"best_epoch_{selected:03}.pth"
        model.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=True)
        digest = sha(checkpoint)
        destination = out / "test"
        if not destination.exists():
            staging = out / ("test_attempt_" + uuid.uuid4().hex)
            evaluate_run(model, data["TEST"], staging, digest)
            os.replace(staging, destination)
        atomic_json(dict(selected_epoch=selected, validation_iou=best,
                         checkpoint=checkpoint.name, checkpoint_sha256=digest,
                         test_frame_count=len(data["TEST"]),
                         completed_utc=datetime.now(timezone.utc).isoformat()), out / "completion.json")


@torch.no_grad()
def evaluate_run(model, samples, out, checkpoint_hash):
    out.mkdir(parents=True, exist_ok=False)
    predictions = out / "predictions"
    predictions.mkdir()
    model.eval()
    ds = prior.CampaignDataset(samples, transform(False))
    rows = []
    for idx, (x, y, _) in enumerate(ds):
        pred = (model(x[None].to(next(model.parameters()).device)).sigmoid() > .5)[0, 0].cpu().numpy()
        sample = samples[idx]
        assert cv2.imwrite(str(predictions / (sample["id"] + ".png")), pred.astype("uint8") * 255)
        rows.append(dict(image_id=sample["id"], group=sample["group"],
                         reference=sample["mask_paths"][0], checkpoint_sha256=checkpoint_hash,
                         **evaluate(y[0].numpy() > 0, pred)))
    append_csv(out / "per_image.csv", rows)


def evaluate_selected(args, config):
    if not args.out or not args.checkpoint_sha256:
        raise ValueError("Evaluation requires --out and --checkpoint-sha256")
    digest = sha(args.checkpoint)
    if digest != args.checkpoint_sha256:
        raise ValueError("Checkpoint SHA-256 does not match the selected checkpoint")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = build(args.arch, device)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True), strict=True)
    manifest = ROOT / "manifests" / config["partitions"][args.partition]
    evaluate_run(model, get_samples(manifest)["TEST"], args.out, digest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--architecture-test", action="store_true")
    parser.add_argument("--arch")
    parser.add_argument("--partition", default="I")
    parser.add_argument("--seed", type=int, default=2981)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/CVC_CORE_V1_FROZEN.yaml")
    parser.add_argument("--checkpoint", type=Path, help="Evaluate a validation-selected checkpoint")
    parser.add_argument("--checkpoint-sha256", help="Expected digest from the result record")
    args = parser.parse_args()
    if args.verify:
        verify_inputs()
        return
    config = yaml.safe_load(args.config.read_text())
    if args.architecture_test:
        torch.set_num_threads(2)
        for name in config["architectures"]:
            model = build(name, "cpu").eval()
            with torch.no_grad():
                output = model(torch.zeros(1, 3, 64, 64))
            print(name, sum(p.numel() for p in model.parameters()), tuple(output.shape))
            assert output.shape == (1, 1, 64, 64) and torch.isfinite(output).all()
        return
    if not args.smoke and config["status"] != "frozen":
        parser.error("full runs require a frozen config")
    if args.checkpoint:
        evaluate_selected(args, config)
        return
    train(args, config)


if __name__ == "__main__":
    main()
