"""CPU verification for the pinned official ColonFormer in its isolated dependency overlay."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
ISO=ROOT/"extension/colonformer_runtime"
sys.path[:0]=[str(ISO/"packages"),str(ROOT/"extension/vendor/ColonFormer")]
import mmcv
import torch
from mmseg.models.segmentors import ColonFormer


def author_model():
    return ColonFormer(
        backbone=dict(type="mit_b3",style="pytorch"),
        decode_head=dict(type="UPerHead",in_channels=[64,128,320,512],in_index=[0,1,2,3],
                         channels=128,dropout_ratio=.1,num_classes=1,
                         norm_cfg=dict(type="BN",requires_grad=True),align_corners=False,
                         decoder_params=dict(embed_dim=768),
                         loss_decode=dict(type="CrossEntropyLoss",use_sigmoid=True,loss_weight=1.)),
        neck=None,auxiliary_head=None,train_cfg={},test_cfg=dict(mode="whole"),pretrained=None)


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.manual_seed(2981)
    model=author_model()
    x=torch.zeros(2,3,64,64)
    result=model(x)
    assert len(result)==4 and all(t.shape==(2,1,64,64) and torch.isfinite(t).all() for t in result)
    sum(t.square().mean() for t in result).backward()
    assert any(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    print(json.dumps(dict(torch=torch.__version__,mmcv=mmcv.__version__,parameters=sum(p.numel() for p in model.parameters()),
                          output_shapes=[list(t.shape) for t in result],cpu_backward=True,
                          weights="random_initialization")),flush=True)
