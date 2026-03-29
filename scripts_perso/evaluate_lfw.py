"""
evaluate_lfw.py
===============
ÉTAPE 4 — Évaluation officielle LFW
Protocole 10-fold avec pairs.txt officiel.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from pathlib import Path
from PIL import Image
import numpy as np


# ══════════════════════════════════════════════════════════════════
#  STUDENT BACKBONE S_b
# ══════════════════════════════════════════════════════════════════
class ResBlock_Student(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1    = nn.Conv2d(in_ch, out_ch, 3,
                                  stride=stride, padding=1, bias=False)
        self.bn1      = nn.BatchNorm2d(out_ch)
        self.conv2    = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2      = nn.BatchNorm2d(out_ch)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch)
            )

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.relu(h + self.shortcut(x))


class StudentBackbone(nn.Module):
    def __init__(self, out_dim=512):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        )
        self.layer1 = nn.Sequential(
            ResBlock_Student(64,  128, stride=1),
            ResBlock_Student(128, 128, stride=1),
        )
        self.layer2 = nn.Sequential(
            ResBlock_Student(128, 256, stride=2),
            ResBlock_Student(256, 256, stride=1),
        )
        self.layer3 = nn.Sequential(
            ResBlock_Student(256, 512, stride=2),
            ResBlock_Student(512, 512, stride=1),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc  = nn.Sequential(
            nn.Linear(512, 512), nn.ReLU(inplace=True),
            nn.Linear(512, out_dim),
        )

    def forward(self, x):
        h = self.stem(x)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.gap(h).view(h.size(0), -1)
        return self.fc(h)


def load_model(backbone_path, device="cpu"):
    ckpt     = torch.load(backbone_path, map_location=device)
    backbone = StudentBackbone(out_dim=ckpt["out_dim"])
    backbone.load_state_dict(ckpt["model_state_dict"])
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad = False
    backbone.to(device)
    print(f"✅  S_b chargé (epoch={ckpt['epoch']}, loss={ckpt['loss']:.4f})")
    return backbone


# ══════════════════════════════════════════════════════════════════
#  LECTURE PAIRS.TXT OFFICIEL
# ══════════════════════════════════════════════════════════════════
def read_pairs_txt(pairs_file):
    pairs_file = Path(pairs_file)
    if not pairs_file.exists():
        raise FileNotFoundError(
            f"❌ Fichier introuvable : {pairs_file}\n"
            f"   Vérifie le chemin : {pairs_file.resolve()}"
        )

    with open(pairs_file, "r") as f:
        lines = f.read().strip().split("\n")

    header     = lines[0].split("\t")
    n_folds    = int(header[0])
    n_per_fold = int(header[1])
    print(f"   {n_folds} folds × {n_per_fold} paires × 2 "
          f"= {n_folds * n_per_fold * 2:,} paires total")

    pairs = []
    idx   = 1
    for fold in range(n_folds):
        for _ in range(n_per_fold):     # positives
            parts = lines[idx].split("\t")
            name  = parts[0]
            img1  = f"{name}_{int(parts[1]):04d}"
            img2  = f"{name}_{int(parts[2]):04d}"
            pairs.append((img1, img2, 1, fold))
            idx  += 1
        for _ in range(n_per_fold):     # negatives
            parts = lines[idx].split("\t")
            img1  = f"{parts[0]}_{int(parts[1]):04d}"
            img2  = f"{parts[2]}_{int(parts[3]):04d}"
            pairs.append((img1, img2, 0, fold))
            idx  += 1

    return pairs, n_folds


# ══════════════════════════════════════════════════════════════════
#  INDEX — cherche récursivement dans les sous-dossiers ✅ CORRIGÉ
# ══════════════════════════════════════════════════════════════════
def build_index(image_dir):
    """
    Structure attendue :
        lfw-deepfunneled-V1/
            Aaron_Eckhart/
                Aaron_Eckhart_0001.jpg
            ...
    """
    image_dir = Path(image_dir)
    index     = {}

    # Cherche récursivement dans tous les sous-dossiers
    for img in image_dir.rglob("*.jpg"):
        index[img.stem] = img

    for img in image_dir.rglob("*.png"):
        index[img.stem] = img

    print(f"   Index : {len(index):,} entrées")
    return index


# ══════════════════════════════════════════════════════════════════
#  EXTRACTION DES FEATURES
# ══════════════════════════════════════════════════════════════════
def extract_features(model, index, stems_needed,
                     image_size=16, batch_size=64, device="cpu"):
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5]*3, std=[0.5]*3),
    ])

    found   = [s for s in stems_needed if s in index]
    missing = [s for s in stems_needed if s not in index]

    if missing:
        print(f"   ⚠️  {len(missing):,} stems introuvables")
        print(f"      Exemple : {missing[0]}")

    features = {}
    for start in range(0, len(found), batch_size):
        batch  = found[start:start + batch_size]
        imgs, valids = [], []
        for stem in batch:
            try:
                imgs.append(transform(Image.open(index[stem]).convert("RGB")))
                valids.append(stem)
            except Exception:
                pass
        if not imgs:
            continue
        tensor = torch.stack(imgs).to(device)
        with torch.no_grad():
            feats = F.normalize(model(tensor), dim=1)
        for i, stem in enumerate(valids):
            features[stem] = feats[i].cpu()
        done = min(start + batch_size, len(found))
        print(f"   [{done:>6,}/{len(found):,}]  "
              f"{done/len(found)*100:5.1f}%", end="\r")

    print(f"\n✅  {len(features):,} features extraites")
    return features


# ══════════════════════════════════════════════════════════════════
#  ÉVALUATION 10-FOLD
# ══════════════════════════════════════════════════════════════════
def evaluate(pairs, features, n_folds):
    sims, labels, folds = [], [], []
    skip = 0

    for stem1, stem2, label, fold in pairs:
        if stem1 not in features or stem2 not in features:
            skip += 1
            continue
        sim = F.cosine_similarity(
            features[stem1].unsqueeze(0),
            features[stem2].unsqueeze(0)
        ).item()
        sims.append(sim)
        labels.append(label)
        folds.append(fold)

    sims   = np.array(sims)
    labels = np.array(labels)
    folds  = np.array(folds)

    if skip > 0:
        print(f"   ⚠️  {skip:,} paires ignorées (images manquantes)")

    print(f"   Paires évaluées   : {len(sims):,}")
    print(f"   Sim. positives    : {sims[labels==1].mean():.4f}")
    print(f"   Sim. négatives    : {sims[labels==0].mean():.4f}")
    print(f"   Séparation        : "
          f"{sims[labels==1].mean() - sims[labels==0].mean():.4f}")

    accs = []
    for fold in range(n_folds):
        val_mask   = (folds == fold)
        train_mask = ~val_mask
        best_acc, best_thr = 0.0, 0.0
        for thr in np.arange(-1.0, 1.0, 0.005):
            preds = (sims[train_mask] >= thr).astype(int)
            acc   = (preds == labels[train_mask]).mean()
            if acc > best_acc:
                best_acc, best_thr = acc, thr
        preds = (sims[val_mask] >= best_thr).astype(int)
        accs.append((preds == labels[val_mask]).mean())

    return np.mean(accs) * 100, np.std(accs) * 100, accs


# ══════════════════════════════════════════════════════════════════
#  Script principal
# ══════════════════════════════════════════════════════════════════
if __name__ == "__main__":

    # ─── Configuration ─────────────────────────────────────────
    BACKBONE_PATH = "checkpoints/student_backbone.pth"
    PAIRS_FILE    = "testdata_externe/pairs.txt"           # ✅ CORRIGÉ
    IMAGE_DIR     = "testdata_externe/lfw-deepfunneled-V1" # ✅ CORRIGÉ
    IMAGE_SIZE    = 16
    BATCH_SIZE    = 64
    DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"
    # ───────────────────────────────────────────────────────────

    print(f"\n{'='*60}")
    print(f"  GDRD — Évaluation LFW Officielle @ 16×16")
    print(f"{'='*60}")
    print(f"  Device     : {DEVICE}")
    print(f"  Images     : {IMAGE_DIR}")
    print(f"  Pairs file : {PAIRS_FILE}")
    print(f"{'='*60}\n")

    print("📦 Chargement du modèle...")
    model = load_model(BACKBONE_PATH, device=DEVICE)
    print()

    print("📋 Lecture de pairs.txt...")
    pairs, n_folds = read_pairs_txt(PAIRS_FILE)
    stems_needed   = set()
    for s1, s2, _, _ in pairs:
        stems_needed.add(s1)
        stems_needed.add(s2)
    print(f"   {len(stems_needed):,} images uniques nécessaires\n")

    print("📁 Construction de l'index...")
    index = build_index(IMAGE_DIR)
    print()

    print("🔄 Extraction des features...")
    features = extract_features(model, index, stems_needed,
                                IMAGE_SIZE, BATCH_SIZE, DEVICE)
    print()

    print("📊 Évaluation 10-fold...")
    mean_acc, std_acc, fold_accs = evaluate(pairs, features, n_folds)

    print(f"\n{'='*60}")
    print(f"  RÉSULTATS LFW @ 16×16")
    print(f"{'='*60}")
    print(f"  Accuracy : {mean_acc:.2f}% ± {std_acc:.2f}%")
    print()
    for i, acc in enumerate(fold_accs):
        print(f"  Fold {i+1:>2} : {acc*100:.2f}%")
    print(f"{'='*60}")
    print()
    print("  Comparaison Table I :")
    print(f"  Notre résultat : {mean_acc:.2f}%")
    print(f"  CRRCD  (2024)  :  95.25%")
    print(f"  GDRD   article :  96.13%")
    print(f"  ArcFace (2019) :  92.30%")
    print(f"  SKD     (2019) :  85.87%")
    if mean_acc >= 90:
        print("\n  ✅  Excellent !")
    elif mean_acc >= 80:
        print("\n  ✅  Bon résultat")
    else:
        print("\n  ⚠️  Correct — plus de données améliorerait")
    print(f"{'='*60}")