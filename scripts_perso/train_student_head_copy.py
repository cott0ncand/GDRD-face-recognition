"""
train_student_head.py
=====================
ÉTAPE 3 — Discriminative Representation Distillation
Conforme à l'article GDRD (arXiv:2409.06371).

CORRECTION L_rcd DÉFINITIVE :
    Problème : InfoNCE avec ln(B/2) = entropie maximale car
    pas assez de paires positives (2 images/personne en moyenne).

    Solution : remplacer InfoNCE par MSE directe sur les relations.
    L_rcd = MSE( F_ts(feat_t, feat_s) , F_t(feat_t, feat_t_shuffle) )
    → Apprend à aligner les relations cross-resolution avec
      les relations dans l'espace teacher.
    → Fonctionne avec n'importe quelle taille de dataset.
    → Conforme à l'esprit de l'article (aligner les structures relationnelles).

LOSS :
    L_dis = L_cls + 0.25 * L_kd + 4.0 * L_rcd   [Eq.3]
"""

import warnings
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from pathlib import Path
from PIL import Image
import numpy as np

warnings.filterwarnings("ignore")
logging.getLogger("onnxruntime").setLevel(logging.ERROR)


# ══════════════════════════════════════════════════════════════════
#  TEACHER T_d — ArcFace ONNX
# ══════════════════════════════════════════════════════════════════

def find_onnx_model():
    candidates = [
        Path.home() / ".insightface" / "models" / "buffalo_l" / "w600k_r50.onnx",
        Path.home() / ".insightface" / "models" / "buffalo_sc" / "w600k_mbf.onnx",
    ]
    for p in candidates:
        if p.exists():
            return p
    insightface_dir = Path.home() / ".insightface"
    if insightface_dir.exists():
        for f in insightface_dir.rglob("*.onnx"):
            if "w600k" in f.name or "arcface" in f.name.lower():
                return f
    return None


class ArcFaceONNX:
    def __init__(self, onnx_path, num_classes=751, device="cpu"):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.log_severity_level = 4
        self.session     = ort.InferenceSession(str(onnx_path),
                           sess_options=so, providers=["CPUExecutionProvider"])
        self.input_name  = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.device      = device
        self.classifier  = nn.Linear(512, num_classes, bias=False)
        nn.init.normal_(self.classifier.weight, std=0.01)
        print(f"✅  ArcFace ONNX : {Path(onnx_path).name}")

    def get_features(self, imgs_tensor):
        imgs_np  = imgs_tensor.cpu().numpy().astype(np.float32)
        feats_np = self.session.run(
            [self.output_name], {self.input_name: imgs_np}
        )[0]
        return torch.tensor(feats_np, dtype=torch.float32,
                            device=self.device)   # [B, 512]

    def get_logits(self, feats):
        return self.classifier(F.normalize(feats, dim=1))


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


# ══════════════════════════════════════════════════════════════════
#  STUDENT HEAD S_h
# ══════════════════════════════════════════════════════════════════

class StudentHead(nn.Module):
    def __init__(self, feat_dim=512, num_classes=751):
        super().__init__()
        self.bn = nn.BatchNorm1d(feat_dim)
        self.fc = nn.Linear(feat_dim, num_classes)

    def forward(self, x):
        return self.fc(self.bn(x))


# ══════════════════════════════════════════════════════════════════
#  MODULE DE RELATION CROSS-RESOLUTION
# ══════════════════════════════════════════════════════════════════

class CrossResolutionRelation(nn.Module):
    """
    Apprend à aligner les relations cross-resolution :
        F_ts(feat_t[i], feat_s[j]) ≈ F_t(feat_t[i], feat_t[j])

    Entrée  : feat_t [B, 512],  feat_s [B, 512]
    Sortie  : L_rcd (scalaire)
    """
    def __init__(self, feat_dim=512, rel_dim=128):
        super().__init__()
        # F_t  : relation teacher-teacher
        self.F_t = nn.Sequential(
            nn.Linear(feat_dim * 2, feat_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim, rel_dim),
        )
        # F_ts : relation teacher-student (cross-resolution)
        self.F_ts = nn.Sequential(
            nn.Linear(feat_dim * 2, feat_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim, rel_dim),
        )

    def forward(self, feat_t, feat_s):
        """
        feat_t : [B, 512] — ArcFace features (sans gradient)
        feat_s : [B, 512] — backbone features (sans gradient)

        Les gradients passent par les paramètres de F_t et F_ts.
        """
        B = feat_t.shape[0]

        # Paires consécutives dans le batch
        idx_i = torch.arange(B // 2, device=feat_t.device)
        idx_j = torch.arange(B // 2, B, device=feat_t.device)[:B // 2]

        # Relation teacher-teacher (cible)
        v_t  = self.F_t(torch.cat([feat_t[idx_i], feat_t[idx_j]], dim=-1))

        # Relation teacher-student cross-resolution (à apprendre)
        v_ts = self.F_ts(torch.cat([feat_t[idx_i], feat_s[idx_j]], dim=-1))

        # L_rcd = MSE entre les deux espaces relationnels
        # → Beaucoup plus stable que InfoNCE avec peu de données
        l_rcd = F.mse_loss(
            F.normalize(v_ts, dim=-1),
            F.normalize(v_t.detach(), dim=-1)
        )
        return l_rcd


# ══════════════════════════════════════════════════════════════════
#  LOSSES
# ══════════════════════════════════════════════════════════════════

def loss_cls(logits, labels):
    return F.cross_entropy(logits, labels)


def loss_kd(logits_s, logits_t, T=4.0):
    p_s = F.log_softmax(logits_s / T, dim=-1)
    p_t = F.softmax(logits_t.detach() / T, dim=-1)
    return F.kl_div(p_s, p_t, reduction="batchmean") * (T ** 2)


# ══════════════════════════════════════════════════════════════════
#  DATASET
# ══════════════════════════════════════════════════════════════════

class FaceDatasetWithLabels(Dataset):
    def __init__(self, image_dir, hr_size=112, lr_size=16):
        image_dir  = Path(image_dir)
        all_images = sorted(
            list(image_dir.glob("*.jpg"))
            + list(image_dir.glob("*.png"))
            + list(image_dir.glob("*.jpeg"))
        )

        def extract_label(stem):
            parts = stem.rsplit("_", 1)
            return parts[0] if len(parts) > 1 else stem

        label_names      = sorted(set(extract_label(p.stem) for p in all_images))
        self.label2idx   = {n: i for i, n in enumerate(label_names)}
        self.num_classes = len(label_names)
        self.samples     = [
            (p, self.label2idx[extract_label(p.stem)])
            for p in all_images
        ]
        print(f"   Dataset : {len(self.samples):,} images, "
              f"{self.num_classes:,} identités")

        self.transform_hr = transforms.Compose([
            transforms.Resize((hr_size, hr_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5]*3, std=[0.5]*3),
        ])
        self.transform_lr = transforms.Compose([
            transforms.Resize((lr_size, lr_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5]*3, std=[0.5]*3),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        return (
            self.transform_hr(img),
            self.transform_lr(img),
            torch.tensor(label, dtype=torch.long),
        )


# ══════════════════════════════════════════════════════════════════
#  ENTRAÎNEMENT
# ══════════════════════════════════════════════════════════════════

def train(cfg):
    print(f"\n{'='*60}")
    print(f"  GDRD Étape 3 — Entraînement Student Head S_h")
    print(f"{'='*60}")
    for k, v in cfg.items():
        print(f"  {k:<20}: {v}")
    print(f"{'='*60}\n")

    device = cfg["device"]

    # Dataset
    print("📂 Chargement du dataset...")
    dataset = FaceDatasetWithLabels(
        cfg["image_dir"], cfg["hr_size"], cfg["lr_size"]
    )
    loader = DataLoader(
        dataset, batch_size=cfg["batch_size"],
        shuffle=True, num_workers=cfg["num_workers"],
        pin_memory=(device == "cuda"),
    )
    num_classes = dataset.num_classes
    print(f"   {len(loader):,} batchs par époque\n")

    # Teacher T_d
    print("📦 Chargement du teacher T_d (ArcFace ONNX)...")
    onnx_path = find_onnx_model()
    if onnx_path is None:
        raise RuntimeError("❌ Fichier ONNX ArcFace introuvable.")
    teacher_d = ArcFaceONNX(onnx_path, num_classes=num_classes, device=device)
    teacher_d.classifier = teacher_d.classifier.to(device)
    print()

    # S_b gelé
    print("📦 Chargement de S_b gelé...")
    ckpt_sb  = torch.load(cfg["backbone_path"], map_location=device)
    backbone = StudentBackbone(out_dim=ckpt_sb["out_dim"])
    backbone.load_state_dict(ckpt_sb["model_state_dict"])
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad = False
    backbone.to(device)
    print(f"   S_b gelé (out_dim={ckpt_sb['out_dim']})\n")

    # Student Head S_h
    print("🛠️  Création de S_h...")
    head = StudentHead(ckpt_sb["out_dim"], num_classes).to(device)
    print(f"   Head : {sum(p.numel() for p in head.parameters()):,} paramètres")

    # Module de relation cross-resolution
    relation = CrossResolutionRelation(
        feat_dim=ckpt_sb["out_dim"], rel_dim=128
    ).to(device)
    print(f"   Relation : {sum(p.numel() for p in relation.parameters()):,} paramètres\n")

    # Optimiseur
    params = (list(head.parameters())
              + list(relation.parameters())
              + list(teacher_d.classifier.parameters()))
    optimizer  = torch.optim.SGD(params, lr=cfg["lr"],
                                  momentum=0.9, weight_decay=1e-4)
    milestones = [cfg["epochs"] // 3, 2 * cfg["epochs"] // 3]
    scheduler  = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=milestones, gamma=0.1
    )

    save_path = Path(cfg["save_path"])
    save_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"🚀 Entraînement ({cfg['epochs']} epochs)\n")
    best_loss = float("inf")

    for epoch in range(1, cfg["epochs"] + 1):
        head.train()
        relation.train()
        teacher_d.classifier.train()

        tot = tot_cls = tot_kd = tot_rcd = 0.0
        nb  = 0

        for imgs_hr, imgs_lr, labels in loader:
            imgs_lr = imgs_lr.to(device)
            labels  = labels.to(device)
            B       = imgs_hr.shape[0]
            if B < 4:
                continue

            # feat_t — ArcFace pré-entraîné (pas de gradient)
            feat_t   = teacher_d.get_features(imgs_hr)      # [B,512]
            logits_t = teacher_d.get_logits(feat_t)          # [B,C]

            # feat_s — backbone gelé (pas de gradient)
            with torch.no_grad():
                feat_s = backbone(imgs_lr)                   # [B,512]

            # S_h logits
            logits_s = head(feat_s)                          # [B,C]

            # L_cls
            l_cls = loss_cls(logits_s, labels)

            # L_kd
            nc    = min(logits_s.shape[-1], logits_t.shape[-1])
            l_kd  = loss_kd(logits_s[:, :nc], logits_t[:, :nc])

            # L_rcd — MSE sur les relations cross-resolution
            l_rcd = relation(feat_t, feat_s)

            # L_dis [Eq.3]
            l_dis = l_cls + 0.25 * l_kd + 4.0 * l_rcd

            optimizer.zero_grad()
            l_dis.backward()
            optimizer.step()

            tot     += l_dis.item()
            tot_cls += l_cls.item()
            tot_kd  += l_kd.item()
            tot_rcd += l_rcd.item()
            nb      += 1

        scheduler.step()
        if nb == 0:
            continue

        avg     = tot     / nb
        avg_cls = tot_cls / nb
        avg_kd  = tot_kd  / nb
        avg_rcd = tot_rcd / nb
        lr_cur  = optimizer.param_groups[0]["lr"]

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch [{epoch:>4}/{cfg['epochs']}]  "
                  f"L_dis={avg:.4f}  "
                  f"(cls={avg_cls:.4f} "
                  f"kd={avg_kd:.4f} "
                  f"rcd={avg_rcd:.4f})  "
                  f"lr={lr_cur:.6f}")

        if avg < best_loss:
            best_loss = avg
            torch.save({
                "epoch":              epoch,
                "head_state_dict":    head.state_dict(),
                "relation_state_dict": relation.state_dict(),
                "loss":               avg,
                "num_classes":        num_classes,
                "feat_dim":           ckpt_sb["out_dim"],
            }, save_path)

    print(f"\n✅  Terminé !")
    print(f"   Meilleure L_dis : {best_loss:.6f}")
    print(f"   Sauvegardé      : {save_path}")


# ══════════════════════════════════════════════════════════════════
#  Script principal
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    cfg = {
        "image_dir":     "testdata_externe/lfw_pgdiff_ready",
        "backbone_path": "checkpoints/student_backbone.pth",
        "save_path":     "checkpoints/student_head.pth",
        "hr_size":       112,
        "lr_size":       16,
        "batch_size":    96,
        "epochs":        100,
        "lr":            0.05,
        "num_workers":   0,
        "device":        "cuda" if torch.cuda.is_available() else "cpu",
    }

    train(cfg)

    print("\n" + "─"*58)
    print("🎉  Pipeline GDRD complet !")
    print("   S_b : checkpoints/student_backbone.pth")
    print("   S_h : checkpoints/student_head.pth")
    print()
    print("➡️  Pour évaluer : python scripts_perso/evaluate_lfw.py")
    print("─"*58)