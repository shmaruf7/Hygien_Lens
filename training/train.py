"""Fine-tune YOLO26n on partly labelled images.

Most source datasets labelled only one kind of item (e.g. masks). A bare hand
in a masks-only picture is therefore not proof that "no_gloves" is absent, so
the class loss ignores item groups that an image has no labels for.

The model on the website was trained in four rounds on a CPU: 9 epochs at 416 px
without people or collages, 7 at 576 px with both, 4 at 576 px with the
corrected hairnet labels and the photos of hats, then 4 more with chef hats as their own class.
With a GPU, train longer:  python train.py --data clean --epochs 100 --imgsz 640 --device 0
"""
import argparse

import torch
from ultralytics import YOLO
from ultralytics.utils import loss as L

GROUP = [0, 1, 2, 0, 1, 2, 3, 1]  # gloves, hairnet, mask, no_gloves, no_hairnet, no_mask, person, chef_hat

class MaskedBCE(torch.nn.Module):
    mask = None
    def forward(self, pred, target):
        x = torch.nn.functional.binary_cross_entropy_with_logits(pred, target, reduction="none")
        return x if self.mask is None or x.dim() != 3 else x * self.mask.to(x.dtype)

_init, _loss = L.v8DetectionLoss.__init__, L.v8DetectionLoss.loss
def init(self, *a, **k):
    _init(self, *a, **k); self.bce = MaskedBCE()
def loss(self, preds, batch):
    g = torch.tensor(GROUP, device=batch["cls"].device)
    n = batch["img"].shape[0]
    seen = torch.zeros(n, 4, device=g.device)
    seen[batch["batch_idx"].long().view(-1), g[batch["cls"].long().view(-1)]] = 1
    seen[seen.sum(1) == 0] = 1  # a picture with no labels at all is background
    seen[:, 3] = 1  # people are labelled in every picture
    self.bce.mask = seen[:, g].unsqueeze(1)
    return _loss(self, preds, batch)
L.v8DetectionLoss.__init__, L.v8DetectionLoss.loss = init, loss

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--data", required=True, help="folder made by prepare_data.py")
    a.add_argument("--model", default="yolo26n.pt")
    a.add_argument("--epochs", type=int, default=100)
    a.add_argument("--imgsz", type=int, default=640)
    a.add_argument("--batch", type=int, default=16)
    a.add_argument("--device", default="cpu")
    a.add_argument("--project", default="runs")
    a = a.parse_args()
    # Mosaic is off: it would mix pictures that have different kinds of labels.
    YOLO(a.model).train(
        data=f"{a.data}/data.yaml", epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device, project=a.project, name="hygienelens",
        exist_ok=True, optimizer="AdamW", lr0=0.001, lrf=0.05, warmup_epochs=0.5, cos_lr=True, patience=25, seed=0,
        mosaic=0, close_mosaic=0, scale=0.5, translate=0.1, degrees=5, fliplr=0.5,
    )
