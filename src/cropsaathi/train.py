"""Two-phase training: first the new head, then the whole model."""
import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from configs.config import LABEL_SMOOTHING, MODELS_DIR, PHASE1, PHASE2, WEIGHT_DECAY


def class_weights(train_labels, num_classes):
    """Classes with fewer photos get a larger weight."""
    counts = np.bincount(train_labels, minlength=num_classes)
    weights = 1.0 / np.sqrt(np.maximum(counts, 1))
    return torch.tensor(weights / weights.mean(), dtype=torch.float32)


def set_trainable(model, freeze_backbone):
    """If frozen, only the last layer learns."""
    for p in model.parameters():
        p.requires_grad = not freeze_backbone
    for p in model.classifier[-1].parameters():
        p.requires_grad = True


def run_epoch(model, loader, loss_fn, device, optimizer=None, freeze_backbone=False):
    """One pass over the data. With an optimizer it trains, without it only checks."""
    training = optimizer is not None
    model.train(training)
    if training and freeze_backbone:
        model.features.eval()   # keep pretrained batch-norm statistics unchanged

    total_loss, y_true, y_pred = 0.0, [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = loss_fn(logits, labels)
        if training:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * len(labels)
        y_true += labels.tolist()
        y_pred += logits.argmax(1).tolist()

    return total_loss / len(y_true), y_true, y_pred


def fit(model, train_loader, val_loader, train_labels, num_classes,
        save_path=MODELS_DIR / "new_model.pth", phases=(PHASE1, PHASE2)):
    """Train in phases and save the model with the best validation macro-F1."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    train_loss_fn = nn.CrossEntropyLoss(
        weight=class_weights(train_labels, num_classes).to(device),
        label_smoothing=LABEL_SMOOTHING,
    )
    val_loss_fn = nn.CrossEntropyLoss()
    from pathlib import Path
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    best_f1, history = -1.0, []

    for phase in phases:
        set_trainable(model, phase["freeze_backbone"])
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=phase["lr"], weight_decay=WEIGHT_DECAY,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=phase["epochs"])

        for _ in range(phase["epochs"]):
            train_loss, _, _ = run_epoch(model, train_loader, train_loss_fn, device,
                                         optimizer, phase["freeze_backbone"])
            val_loss, y_true, y_pred = run_epoch(model, val_loader, val_loss_fn, device)
            scheduler.step()

            val_f1 = f1_score(y_true, y_pred, labels=list(range(num_classes)),
                              average="macro", zero_division=0)
            history.append(dict(train_loss=train_loss, val_loss=val_loss, val_f1=val_f1))
            print(f"epoch {len(history)} | train loss {train_loss:.4f} | "
                  f"val loss {val_loss:.4f} | val F1 {val_f1:.4f}")

            if val_f1 > best_f1:
                best_f1 = val_f1
                torch.save(model.state_dict(), save_path)

    return history