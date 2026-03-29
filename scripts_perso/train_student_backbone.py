"""
train_student_backbone.py
=========================
ÉTAPE 2 — Generative Representation Distillation
Conforme à l'article GDRD (arXiv:2409.06371).

ENTRÉE  : lfw_pgdiff_ready/  (images 512×512, dossier plat)
          features_pgdiff/   (features T_g, produits par étape 1)
SORTIE  : checkpoints/student_backbone.pth

LOSS : L_gen = MSE( S_b(x̂) , T_g(x̂) )   [Eq.1 de l'article]

USAGE :
    python scripts_perso/train_student_backbone.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from pathlib import Path
from PIL import Image


# ══════════════════════════════════════════════════════════════════
#  STUDENT BACKBONE S_b
#  ResNet18 léger — canaux [128, 256, 512]
#  Entrée : [B, 3, 16, 16]   Sortie : [B, 512]
# ══════════════════════════════════════════════════════════════════

class ResBlock_Student(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3,
                               stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)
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


# ══════════════════════════════════════════════════════════════════
#  DATASET — dossier plat lfw_pgdiff_ready
# ══════════════════════════════════════════════════════════════════

class FaceDataset(Dataset):
    """
    Charge les paires (image LR 16×16,  features T_g [512]).
    Fonctionne avec un dossier plat (pas de sous-dossiers).

    image_dir/   Aaron_Eckhart_Aaron_Eckhart_0001.jpg
    feat_dir/    Aaron_Eckhart_Aaron_Eckhart_0001_feat.pt
    """
    def __init__(self, image_dir, feat_dir, image_size=16):
        image_dir = Path(image_dir)
        feat_dir  = Path(feat_dir)

        self.samples = []
        missing = 0
        for img_path in sorted(
            list(image_dir.glob("*.jpg"))
            + list(image_dir.glob("*.png"))
            + list(image_dir.glob("*.jpeg"))
        ):
            feat_path = feat_dir / f"{img_path.stem}_feat.pt"
            if feat_path.exists():
                self.samples.append((img_path, feat_path))
            else:
                missing += 1

        print(f"   Dataset : {len(self.samples):,} paires trouvées")
        if missing > 0:
            print(f"   ⚠️  {missing:,} images sans features "
                  f"(lance prepare_teacher.py d'abord)")

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, feat_path = self.samples[idx]
        img  = self.transform(Image.open(img_path).convert("RGB"))
        feat = torch.load(feat_path, map_location="cpu").squeeze(0)
        return img, feat


# ══════════════════════════════════════════════════════════════════
#  ENTRAÎNEMENT
# ══════════════════════════════════════════════════════════════════

def train(cfg):
    print(f"\n{'='*60}")
    print(f"  GDRD Étape 2 — Entraînement Student Backbone S_b")
    print(f"{'='*60}")
    for k, v in cfg.items():
        print(f"  {k:<15}: {v}")
    print(f"{'='*60}\n")

    device = cfg["device"]

    # Dataset
    print("📂 Chargement du dataset...")
    dataset = FaceDataset(cfg["image_dir"], cfg["feat_dir"], cfg["image_size"])
    if len(dataset) == 0:
        raise RuntimeError(
            "❌ Aucune paire trouvée.\n"
            "   Lance d'abord prepare_teacher.py."
        )

    loader = DataLoader(
        dataset,
        batch_size  = cfg["batch_size"],
        shuffle     = True,
        num_workers = cfg["num_workers"],
        pin_memory  = (device == "cuda"),
    )
    print(f"   {len(loader):,} batchs par époque\n")

    # Modèle
    print("🛠️  Création de S_b...")
    model    = StudentBackbone(out_dim=cfg["out_dim"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"   {n_params:,} paramètres\n")

    # Optimiseur SGD + MultiStepLR (Section III de l'article)
    optimizer  = torch.optim.SGD(
        model.parameters(), lr=cfg["lr"],
        momentum=0.9, weight_decay=1e-4,
    )
    milestones = [cfg["epochs"] // 3, 2 * cfg["epochs"] // 3]
    scheduler  = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=milestones, gamma=0.1
    )
    criterion = nn.MSELoss()

    save_path = Path(cfg["save_path"])
    save_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"🚀 Entraînement ({cfg['epochs']} epochs, "
          f"lr decay aux epochs {milestones})\n")

    best_loss = float("inf")

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total_loss = 0.0

        for imgs, feats_target in loader:
            imgs         = imgs.to(device)
            feats_target = feats_target.to(device)
            feats_pred   = model(imgs)
            loss         = criterion(feats_pred, feats_target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(loader)
        lr_cur   = optimizer.param_groups[0]["lr"]

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch [{epoch:>4}/{cfg['epochs']}]  "
                  f"L_gen={avg_loss:.6f}  lr={lr_cur:.6f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                "epoch":            epoch,
                "model_state_dict": model.state_dict(),
                "loss":             avg_loss,
                "out_dim":          cfg["out_dim"],
            }, save_path)

    print(f"\n✅  Terminé !")
    print(f"   Meilleure loss : {best_loss:.6f}")
    print(f"   Sauvegardé    : {save_path}")
    return model


def load_frozen_backbone(checkpoint_path, device="cpu"):
    """Charge S_b depuis un checkpoint et le gèle. Utilisé à l'étape 3."""
    ckpt  = torch.load(checkpoint_path, map_location=device)
    model = StudentBackbone(out_dim=ckpt["out_dim"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    model.to(device)
    print(f"✅  S_b chargé et gelé "
          f"(epoch={ckpt['epoch']}, loss={ckpt['loss']:.4f})")
    return model


# ══════════════════════════════════════════════════════════════════
#  Script principal
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    cfg = {
        # ── Chemins ────────────────────────────────────────────
        "image_dir":    "testdata_externe/lfw_pgdiff_ready",  # images alignées
        "feat_dir":     "features_pgdiff",                    # features étape 1
        "save_path":    "checkpoints/student_backbone.pth",

        # ── Architecture ───────────────────────────────────────
        "image_size":   16,
        "out_dim":      512,

        # ── Entraînement (Section III de l'article) ────────────
        "batch_size":   96,     # article : 96
        "epochs":       100,    # article : suffisant pour LFW
        "lr":           0.05,   # article : 0.05
        "num_workers":  0,      # 0 = stable sur Windows

        # ── Device ─────────────────────────────────────────────
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }

    # Entraîner S_b
    model = train(cfg)

    # Vérification finale : charger S_b gelé et tester la shape
    print("\n🔬 Vérification S_b gelé...")
    frozen = load_frozen_backbone(cfg["save_path"], device=cfg["device"])
    dummy  = torch.randn(1, 3, cfg["image_size"], cfg["image_size"]).to(cfg["device"])
    with torch.no_grad():
        out = frozen(dummy)
    print(f"   Input  : {tuple(dummy.shape)}")
    print(f"   Output : {tuple(out.shape)}  ← [B, 512]")

    print("\n" + "─"*58)
    print("➡️  PROCHAINE ÉTAPE : train_student_head.py")
    print("   L_dis = L_cls + 0.25*L_kd + 4.0*L_rcd  [Eq.3]")
    print("   Teacher discriminatif = ArcFace (T_d)")
    print("─"*58)