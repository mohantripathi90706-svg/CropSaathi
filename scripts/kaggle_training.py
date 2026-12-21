"""Original dataset preparation and training cells for a Kaggle session."""
import os, pandas as pd

IMG = (".jpg", ".jpeg", ".png")
PV  = "/kaggle/input/datasets/abdallahalidev/plantvillage-dataset"
RICE_LAB = "/kaggle/input/datasets/minhhuy2810/rice-diseases-image-dataset/LabelledRice/Labelled"

# PlantVillage ka color folder dhoondho
COLOR = None
for r, d, f in os.walk(PV):
    if os.path.basename(r).lower() == "color":
        COLOR = r
        break
print("COLOR path:", COLOR)

def norm(s):
    return s.lower().replace(" ", "_")

PV_MAP = {
 "tomato___early_blight": "tomato_early_blight",
 "tomato___late_blight": "tomato_late_blight",
 "tomato___septoria_leaf_spot": "tomato_septoria_leaf_spot",
 "tomato___leaf_mold": "tomato_leaf_mold",
 "tomato___healthy": "tomato_healthy",
 "potato___early_blight": "potato_early_blight",
 "potato___late_blight": "potato_late_blight",
 "potato___healthy": "potato_healthy",
 "corn_(maize)___common_rust_": "maize_common_rust",
 "corn_(maize)___northern_leaf_blight": "maize_northern_leaf_blight",
 "corn_(maize)___cercospora_leaf_spot_gray_leaf_spot": "maize_gray_leaf_spot",
 "corn_(maize)___healthy": "maize_healthy",
}
RICE_MAP = {
 "BrownSpot": "rice_brown_spot",
 "LeafBlast": "rice_leaf_blast",
 "Healthy":   "rice_healthy",
}

rows, matched = [], set()
for cls in os.listdir(COLOR):
    key = norm(cls)
    if key in PV_MAP:
        matched.add(key)
        for fn in os.listdir(os.path.join(COLOR, cls)):
            if fn.lower().endswith(IMG):
                rows.append((os.path.join(COLOR, cls, fn), PV_MAP[key], "plantvillage"))

for cls, label in RICE_MAP.items():
    for fn in os.listdir(os.path.join(RICE_LAB, cls)):
        if fn.lower().endswith(IMG):
            rows.append((os.path.join(RICE_LAB, cls, fn), label, "rice"))

df = pd.DataFrame(rows, columns=["path", "label", "source"])
print(df.label.value_counts().sort_index())
print("\nTotal images:", len(df), "| classes:", df.label.nunique())
print("Not matched (check naming):", set(PV_MAP) - matched)

df.to_csv("/kaggle/working/manifest.csv", index=False)

import hashlib
from PIL import Image
from sklearn.model_selection import train_test_split

df = pd.read_csv("/kaggle/working/manifest.csv")
print("Start:", len(df))

# 1. corrupt images hatao
def ok(p):
    try:
        with Image.open(p) as im:
            im.verify()
        return True
    except Exception:
        return False

df["ok"] = df.path.apply(ok)
print("Corrupt:", (~df.ok).sum())
df = df[df.ok].drop(columns="ok")

# 2. exact duplicates hatao (md5)
def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        h.update(f.read())
    return h.hexdigest()

df["md5"] = df.path.apply(md5)
dups = df.duplicated("md5", keep="first").sum()
print("Exact duplicates:", dups)
df = df.drop_duplicates("md5", keep="first")

# agar ek hi photo do alag labels me ho to wo bhi check
conflict = df.groupby("md5").label.nunique()
print("Same photo, multiple labels:", (conflict > 1).sum())

# 3. split (fixed seed)
train, temp = train_test_split(df, test_size=0.30, stratify=df.label, random_state=42)
val, test   = train_test_split(temp, test_size=0.50, stratify=temp.label, random_state=42)
df["split"] = "train"
df.loc[val.index, "split"] = "val"
df.loc[test.index, "split"] = "test"

print(df.pivot_table(index="label", columns="split", values="path", aggfunc="count"))
df.to_csv("/kaggle/working/manifest_clean.csv", index=False)

import torch, torch.nn as nn, numpy as np, pandas as pd, json, time
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T, models
from PIL import Image
from sklearn.metrics import f1_score

dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", dev)

df = pd.read_csv("/kaggle/working/manifest_clean.csv")
classes = sorted(df.label.unique())
c2i = {c: i for i, c in enumerate(classes)}
df["y"] = df.label.map(c2i)
json.dump(classes, open("/kaggle/working/labels.json", "w"), indent=1)

norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
train_tf = T.Compose([
    T.RandomResizedCrop(224, scale=(0.6, 1.0)),
    T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
    T.ColorJitter(0.3, 0.3, 0.3, 0.05),
    T.RandomApply([T.GaussianBlur(5, (0.1, 2.0))], p=0.2),
    T.ToTensor(), norm])
eval_tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), norm])

class DS(Dataset):
    def __init__(self, d, tf): self.d, self.tf = d.reset_index(drop=True), tf
    def __len__(self): return len(self.d)
    def __getitem__(self, i):
        r = self.d.iloc[i]
        return self.tf(Image.open(r.path).convert("RGB")), r.y

tr, va, te = [df[df.split == s] for s in ("train", "val", "test")]
dl_tr = DataLoader(DS(tr, train_tf), batch_size=64, shuffle=True,  num_workers=2, pin_memory=True)
dl_va = DataLoader(DS(va, eval_tf),  batch_size=64, shuffle=False, num_workers=2)
dl_te = DataLoader(DS(te, eval_tf),  batch_size=64, shuffle=False, num_workers=2)

cnt = tr.y.value_counts().sort_index().values
w = torch.tensor((cnt.sum() / cnt) ** 0.5, dtype=torch.float32)
w = (w / w.mean()).to(dev)
print(len(tr), len(va), len(te), "| classes:", len(classes))

model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2)
model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(classes))
model = model.to(dev)

total = sum(p.numel() for p in model.parameters())
print("total params:", f"{total:,}")

crit = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))

def run_epoch(dl, opt=None):
    train = opt is not None
    model.train(train)
    ys, ps, tot = [], [], 0.0
    for x, y in dl:
        x, y = x.to(dev), y.to(dev)
        with torch.set_grad_enabled(train), torch.autocast(dev, enabled=(dev == "cuda")):
            out = model(x); loss = crit(out, y)
        if train:
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        tot += loss.item() * len(y)
        ys += y.tolist(); ps += out.argmax(1).tolist()
    return tot / len(ys), f1_score(ys, ps, average="macro")

best = 0
def fit(epochs, lr, freeze_backbone):
    global best
    for p in model.features.parameters(): p.requires_grad = not freeze_backbone
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for e in range(epochs):
        t = time.time()
        trl, trf = run_epoch(dl_tr, opt); sch.step()
        with torch.no_grad(): val_l, val_f = run_epoch(dl_va)
        print(f"ep{e+1}/{epochs} train_loss {trl:.3f} f1 {trf:.3f} | val_loss {val_l:.3f} f1 {val_f:.3f} | {time.time()-t:.0f}s")
        if val_f > best:
            best = val_f; torch.save(model.state_dict(), "/kaggle/working/best.pt")

fit(2, 1e-3, freeze_backbone=True)    # sirf last layer
fit(5, 1e-4, freeze_backbone=False)   # poora fine-tune
print("best val macro-F1:", round(best, 4))
