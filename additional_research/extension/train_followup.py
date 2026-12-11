"""Run prespecified follow-up arms through the frozen core trainer without editing it."""
import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
import campaign as core

DATASETS = {
    "BUSI": ("M1B_CORRECTED_BUSI_SPLIT.csv", (546,117,117)),
    "BUSI_V2": ("BUSI_V2_FROZEN.csv", (546,117,117)),
    "GlaS": ("M1_GLAS_OFFICIAL_SPLIT.csv", (70,15,80)),
}
ROLES = ("TRAIN","VAL","TEST")
base_build, base_transform, base_samples = core.build, core.transform, core.get_samples


def crossmodality(dataset):
    filename, expected = DATASETS[dataset]
    result = {key: [] for key in ROLES}
    with (ROOT/"manifests"/filename).open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        identity = row["image_id"]
        if dataset in ("BUSI","BUSI_V2"):
            strata = row["category"]
            root = core.HIST/"inputs/busi_temp/Dataset_BUSI_with_GT"/strata
            image = root/identity
            masks = [root/m for m in row["mask_files"].split(";")]
            assert len(masks) == int(row["num_masks"])
            role = row["split"].upper()
        else:
            strata = row["assigned_partition"]
            role = "TEST" if strata.startswith("TEST") else strata
            found = {}
            for kind in ("images","masks"):
                files = [p for sub in ("train","val","test")
                         if (p:=core.HIST/"inputs/glas"/kind/sub/(identity+".png")).is_file()]
                assert len(files)==1,(identity,kind,files)
                found[kind] = files[0]
            image,masks = found["images"],[found["masks"]]
        assert image.is_file() and all(path.is_file() for path in masks), identity
        result[role].append(dict(id=identity,img_path=str(image),mask_paths=list(map(str,masks)),group=strata))
    assert tuple(map(len,result.values()))==expected
    assert len({s["id"] for role in result.values() for s in role})==sum(expected)
    return result


def letterbox(train):
    p=core.prior
    base=base_transform(train).transforms[:-2]
    import albumentations as a
    return p.Compose([*base,a.LongestMaxSize(512,interpolation=core.cv2.INTER_LINEAR),
                      a.PadIfNeeded(512,512,border_mode=core.cv2.BORDER_CONSTANT,value=0,mask_value=0),
                      p.Normalize()])


def groupnorm(module):
    for name, child in module.named_children():
        if isinstance(child, core.nn.BatchNorm2d):
            groups = max(g for g in range(1,33) if child.num_features % g == 0)
            setattr(module, name, core.nn.GroupNorm(groups,child.num_features,eps=child.eps,affine=child.affine))
        else:
            groupnorm(child)
    return module


def groupkan(device):
    from vendor.GroupKAN.channel_block import GroupKANChannelBlock

    class Projection(GroupKANChannelBlock):
        def forward(self, x):
            return super().forward(x.unsqueeze(0)).squeeze(0)

    model = base_build("NoKAN", "cpu")
    layer = model.block2[0].layer
    for name in ("fc1", "fc2", "fc3"):
        previous = getattr(layer, name)
        assert previous.in_features == previous.out_features == 256
        setattr(layer, name, Projection(256, group=16, grid_size=5, spline_order=3))
    return model.to(device)


def kaf(device):
    from vendor.KAF.kaf_act import RFFActivation

    class DeviceSafeRFF(RFFActivation):
        def _apply(self, fn, recurse=True):
            return core.nn.Module._apply(self, fn, recurse=recurse)

    model = base_build("NoKAN", "cpu")
    layer = model.block2[0].layer
    for name in ("fc1", "fc2", "fc3"):
        linear = getattr(layer, name)
        activation = DeviceSafeRFF(num_grids=9, dropout=0.0, use_layernorm=False)
        with core.torch.no_grad():
            activation(core.torch.zeros(1, linear.in_features))
        setattr(layer, name, core.nn.Sequential(activation, linear))
    return model.to(device)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",required=True,type=Path)
    parser.add_argument("--arch",required=True)
    parser.add_argument("--partition",default="I")
    parser.add_argument("--seed",type=int,default=2981)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--benchmark",action="store_true")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--checkpoint", type=Path, help="Evaluate a validation-selected checkpoint")
    parser.add_argument("--checkpoint-sha256", help="Expected digest from the result record")
    args=parser.parse_args()
    definition=core.yaml.safe_load(args.config.read_text())
    parent=ROOT/"configs/CVC_CORE_V1_FROZEN.yaml"
    assert core.sha(parent)==definition["parent_sha256"]
    config=core.yaml.safe_load(parent.read_text())
    config.update(definition["overrides"])
    config["followup_source_sha256"]=core.sha(Path(__file__))
    config["followup_config_sha256"]=core.sha(args.config)
    dataset=definition["dataset"]
    assert args.arch in definition["architectures"] and str(args.partition) in definition["partitions"]
    if dataset in DATASETS:
        samples=crossmodality(dataset)
        core.get_samples=lambda _:samples
        config["partitions"]={"I":DATASETS[dataset][0]}
    else:
        samples=base_samples(ROOT/"manifests"/config["partitions"][args.partition])
    if definition.get("preprocessing")=="letterbox":
        core.transform=letterbox
    if config.get("normalization")=="GroupNorm":
        core.build=lambda name, device:groupnorm(base_build(name,"cpu")).to(device)
    if args.arch == "GroupKAN_GKT":
        core.prior.EXPECTED_PARAMS[args.arch] = 5916769
        core.build = lambda name, device: groupkan(device)
        config["groupkan_source_sha256"] = {
            p.name: core.sha(p) for p in (ROOT/"extension/vendor/GroupKAN").glob("*.py")
        }
    if args.arch == "KAF_RFF":
        core.prior.EXPECTED_PARAMS[args.arch] = 6012802
        core.build = lambda name, device: kaf(device)
        config["kaf_source_sha256"]=core.sha(ROOT/"extension/vendor/KAF/kaf_act.py")
    if args.arch == "ColonFormer":
        from colonformer_preflight import ISO, author_model

        class FinalLogits(core.nn.Module):
            def __init__(self):
                super().__init__()
                self.model=author_model()

            def forward(self, inputs):
                return self.model(inputs)[0]

        core.prior.EXPECTED_PARAMS[args.arch]=52944528
        core.build=lambda name,device:FinalLogits().to(device)
        config["colonformer_preflight_sha256"]=core.sha(ROOT/"extension/colonformer_preflight.py")
        config["colonformer_sources_sha256"]={
            str(path.relative_to(ROOT/"extension/vendor/ColonFormer")):core.sha(path)
            for path in sorted((ROOT/"extension/vendor/ColonFormer/mmseg").rglob("*.py"))
        }
    if args.verify:
        core.torch.set_num_threads(2)
        model=core.build(args.arch,"cpu").eval()
        assert sum(v.numel() for v in model.parameters()) == {
            **core.prior.EXPECTED_PARAMS,"SpatialMatchedMLP":7759960}[args.arch]
        for role, entries in samples.items():
            ds=core.prior.CampaignDataset(entries,core.transform(False))
            x,y,_=ds[0]
            assert tuple(x.shape)==(3,512,512) and tuple(y.shape)==(1,512,512), role
        with core.torch.inference_mode():
            assert core.torch.isfinite(model(core.torch.zeros(1,3,64,64))).all()
        print(dataset,args.arch,{k:len(v) for k,v in samples.items()},flush=True)
        return
    if args.checkpoint:
        core.evaluate_selected(args, config)
        return
    if args.arch != "ColonFormer":
        core.train(args,config)
        return
    original_loader = core.torch.utils.data.DataLoader

    def colonformer_loader(*positional, **keywords):
        if keywords.get("shuffle") is True:
            assert keywords["batch_size"] == 2 and len(positional[0]) == 431
            keywords["drop_last"] = True
        return original_loader(*positional, **keywords)

    core.torch.utils.data.DataLoader = colonformer_loader
    try:
        core.train(args, dict(config, colonformer_training_drop_last=True,
                              colonformer_dropped_frames_per_epoch=1))
    finally:
        core.torch.utils.data.DataLoader = original_loader


if __name__=="__main__":
    main()
