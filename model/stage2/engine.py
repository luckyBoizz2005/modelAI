"""Loss, epoch execution, portable checkpoints and reproducible random state."""
"Tinh loss,run epoch va early stopping"
import math
import random
import time
from contextlib import nullcontext

import numpy as np
import torch
from torch.nn import functional as F

from .metrics import segmentation_metrics, summarize
from .file_io import atomic_output

"early stopping"
class EarlyStopping:
    """Maximize validation Dice; persist patience across interrupted jobs."""

    def __init__(self, patience=0, min_delta=0.0):
        if patience < 0 or min_delta < 0 or not math.isfinite(min_delta):
            raise ValueError("Early stopping requires patience >= 0 and finite min_delta >= 0")
        self.patience, self.min_delta = patience, min_delta
        self.best_score, self.best_epoch, self.bad_epochs = -1.0, 0, 0

    @property
    def stopped(self):
        return self.patience > 0 and self.bad_epochs >= self.patience

    def step(self, score, epoch):
        if not math.isfinite(score):
            raise ValueError("Validation Dice must be finite")
        if score > self.best_score + self.min_delta:
            self.best_score, self.best_epoch, self.bad_epochs = score, epoch, 0
        else:
            self.bad_epochs += 1
        return self.stopped

    def state_dict(self):
        return {"patience": self.patience, "min_delta": self.min_delta,
                "best_score": self.best_score, "best_epoch": self.best_epoch,
                "bad_epochs": self.bad_epochs, "stopped": self.stopped}

    def load_state_dict(self, state):
        if self.patience != state["patience"] or self.min_delta != state["min_delta"]:
            raise ValueError("Resume preserves early-stopping settings")
        self.best_score = state["best_score"]
        self.best_epoch = state["best_epoch"]
        self.bad_epochs = state["bad_epochs"]

"Tinh loss"
def segmentation_loss(logits, target):
    if logits.ndim != 5 or logits.shape[1] != 2 or target.shape != logits.shape[:1] + logits.shape[2:]:
        raise ValueError("Expected logits (B,2,X,Y,Z), target (B,X,Y,Z)")
    ce = F.cross_entropy(logits.float(), target)
    prob = logits.float().softmax(dim=1)[:, 1]
    truth = target.float()
    dims = (1, 2, 3)
    dice = (2*(prob*truth).sum(dims)+1e-6)/(prob.sum(dims)+truth.sum(dims)+1e-6)
    return 0.5*(1-dice.mean()) + 0.5*ce

"Dat seed ban dau cho mo hinh"
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

"In trang thai hien tai de dua vao checkpoint"
def random_state():
    s = np.random.get_state()
    return {"python": random.getstate(), "numpy": [s[0], s[1].tolist(), s[2], s[3], s[4]],
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}

"Khoi phuc trang thai ngau nhien"
def restore_random_state(state):
    random.setstate(state["python"])
    s = state["numpy"]
    np.random.set_state((s[0], np.asarray(s[1], dtype=np.uint32), s[2], s[3], s[4]))
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state["cuda"]:
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])

"Doi trang thai giua cuda or cpu"
def resolve_device(name):
    name = "cuda" if name == "auto" and torch.cuda.is_available() else "cpu" if name == "auto" else name
    device = torch.device(name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Supported devices: auto, cpu, cuda, cuda:N")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; use --device cpu")
    return device

"Duyet cac batch"
def run_epoch(model, loader, device, grid, optimizer=None, scaler=None,
              amp=False, grad_clip=1.0, max_batches=None, progress_callback=None):
    training = optimizer is not None
    model.train(training)
    total, count, rows = 0.0, 0, []
    started = time.monotonic()
    context = nullcontext() if training else torch.inference_mode()
    with context:
        for step, batch in enumerate(loader):
            if max_batches is not None and step >= max_batches:
                break
            x = batch["input"]
            if x.ndim == 5 and getattr(model, "use_channels_last_3d", False):
                x = x.to(device, non_blocking=True, memory_format=torch.channels_last_3d)
            else:
                x = x.to(device, non_blocking=True)
            y = batch["target"].to(device, dtype=torch.long, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(x)
                loss = segmentation_loss(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite segmentation loss")
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=not amp)
                scaler.step(optimizer)
                scaler.update()
            total += float(loss.detach())*x.shape[0]
            count += x.shape[0]
            pred = logits.detach().argmax(dim=1).to(torch.uint8).cpu().numpy()
            for sid, p, t in zip(batch["sample_id"], pred, batch["target"].cpu().numpy()):
                rows.append({"sample_id": sid, **segmentation_metrics(p, t, grid)})
            if progress_callback and (step == 0 or (step+1) % 10 == 0 or step+1 == len(loader)):
                progress_callback({"batch": step+1, "batches": len(loader), "samples": count,
                                   "loss_running": total/count,
                                   "elapsed_seconds": time.monotonic()-started})
    if count == 0:
        raise ValueError("No batches processed")
    return {"loss": total/count, **summarize(rows)}, rows

"ghi trang thai ma train.py truyen vao"
def save_checkpoint(path, payload):
    with atomic_output(path) as temporary:
        torch.save(payload, temporary)

"Napcheckpoint vao cpu"
def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported Stage 2 checkpoint format")
    return checkpoint
