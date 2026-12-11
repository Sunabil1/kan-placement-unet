"""Exercise dataset loading, loss, state restoration and evaluation on synthetic masks."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "additional_research/scripts"))
from campaign import build, evaluate_run, loss, prior, sha

torch.set_num_threads(2)
with TemporaryDirectory() as directory:
    d = Path(directory)
    image = np.zeros((64, 64, 3), np.uint8)
    mask = np.zeros((64, 64), np.uint8)
    mask[16:32, 16:32] = 255
    assert cv2.imwrite(str(d / "image.png"), image)
    assert cv2.imwrite(str(d / "mask.png"), mask)
    sample = dict(id="synthetic", img_path=str(d / "image.png"),
                  mask_paths=[str(d / "mask.png")], group="synthetic")
    dataset = prior.CampaignDataset([sample], transform=prior.Compose([prior.Normalize()]))
    x, y, _ = dataset[0]
    model = build("NoKAN", "cpu")
    batch, labels = x.unsqueeze(0).repeat(2, 1, 1, 1), y.unsqueeze(0).repeat(2, 1, 1, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    objective = loss(model(batch), labels)
    assert torch.isfinite(objective)
    objective.backward()
    optimizer.step()
    checkpoint = d / "synthetic.pth"
    torch.save(model.state_dict(), checkpoint)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    import campaign
    campaign.transform = lambda _: prior.Compose([prior.Normalize()])
    evaluate_run(model, [sample], d / "evaluation", sha(checkpoint))
    assert (d / "evaluation/predictions/synthetic.png").is_file()
    assert "synthetic" in (d / "evaluation/per_image.csv").read_text()
print("Synthetic loader, optimization step, checkpoint reload and held-out evaluator passed.")
