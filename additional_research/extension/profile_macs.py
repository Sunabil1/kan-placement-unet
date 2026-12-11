"""Count exercised matrix/conv MACs on a common input, with spline terms explicit."""
import json
from collections import Counter
from train_followup import base_build, core, groupkan

torch=core.torch
nn=core.nn


def count(name):
    model=(groupkan("cpu") if name=="GroupKAN_GKT" else base_build(name,"cpu")).eval()
    values=Counter()
    def observe(layer, args, result):
        x=args[0]
        if isinstance(layer,nn.Conv2d):
            values["conv2d_macs"]+=result.numel()*layer.in_channels//layer.groups*layer.weight.shape[-1]*layer.weight.shape[-2]
        elif isinstance(layer,nn.Linear):
            values["linear_macs"]+=result.numel()*layer.in_features
        else:
            vectors=x.numel()//layer.in_features
            coeff=layer.spline_weight.shape[-1]
            values["kan_base_macs"]+=vectors*layer.out_features*layer.in_features
            values["spline_projection_macs"]+=vectors*layer.out_features*layer.in_features*coeff
            if layer.enable_standalone_scale_spline:
                values["spline_scaler_multiplies"]+=layer.spline_weight.numel()
    for layer in model.modules():
        if isinstance(layer,(nn.Conv2d,nn.Linear)) or (hasattr(layer,"b_splines") and hasattr(layer,"spline_weight")):
            layer.register_forward_hook(observe)
    with torch.inference_mode():
        model(torch.zeros(1,3,512,512))
    names=("conv2d_macs","linear_macs","kan_base_macs","spline_projection_macs","spline_scaler_multiplies")
    return dict(architecture=name,parameters=sum(p.numel() for p in model.parameters()),
                counted_macs=sum(values[k] for k in names[:-1]),**{k:values[k] for k in names})


if __name__=="__main__":
    torch.set_num_threads(2)
    for name in (*core.prior.EXPECTED_PARAMS,"SpatialMatchedMLP","GroupKAN_GKT"):
        print(json.dumps(count(name)),flush=True)
