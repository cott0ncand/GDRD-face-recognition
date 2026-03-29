"""
train_student_head.py
=====================
ÉTAPE 3 — Discriminative Representation Distillation

REPRISE AUTOMATIQUE :
    - Si checkpoints/student_head_resume.pth existe → reprend depuis la dernière epoch
    - Ctrl+C → sauvegarde immédiatement avant de quitter
    - Relance le script → continue depuis le dernier checkpoint

USAGE :
    python scripts_perso/train_student_head.py
    (Ctrl+C pour arrêter proprement, relancer pour continuer)
"""

import warnings
import logging
import signal
import sys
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
#  ArcFace ONNX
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
    def __init__(self, onnx_path, num_classes=5749, device="cpu"):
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
        return torch.tensor(feats_np, dtype=torch.float32, device=self.device)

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
    def __init__(self, feat_dim=512, num_classes=5749):
        super().__init__()
        self.bn = nn.BatchNorm1d(feat_dim)
        self.fc = nn.Linear(feat_dim, num_classes)

    def forward(self, x):
        return self.fc(self.bn(x))


# ══════════════════════════════════════════════════════════════════
#  MODULE DE RELATION L_rcd  — SYNTAXE CORRIGÉE
# ══════════════════════════════════════════════════════════════════
class CrossResolutionRelation(nn.Module):
    def __init__(self, feat_dim=512, rel_dim=128):
        super().__init__()
        self.F_t = nn.Sequential(
            nn.Linear(feat_dim * 2, feat_dim), nn.ReLU(inplace=True),
            nn.Linear(feat_dim, rel_dim),
        )
        self.F_ts = nn.Sequential(
            nn.Linear(feat_dim * 2, feat_dim), nn.ReLU(inplace=True),
            nn.Linear(feat_dim, rel_dim),
        )

    def forward(self, feat_t, feat_s):
        B     = feat_t.shape[0]
        i_idx = torch.arange(B // 2, device=feat_t.device)
        j_idx = torch.arange(B // 2, B, device=feat_t.device)[:B // 2]

        # Relation teacher-teacher (cible)
        v_t  = self.F_t(torch.cat([feat_t[i_idx], feat_t[j_idx]], dim=-1))

        # Relation teacher-student cross-resolution
        v_ts = self.F_ts(torch.cat([feat_t[i_idx], feat_s[j_idx]], dim=-1))

        return F.mse_loss(
            F.normalize(v_ts, dim=-1),
            F.normalize(v_t.detach(), dim=-1)
        )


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
#  SAUVEGARDE / CHARGEMENT CHECKPOINT
# ══════════════════════════════════════════════════════════════════
def save_checkpoint(path, epoch, head, relation, teacher_d,
                    optimizer, scheduler, best_loss,
                    num_classes, feat_dim, label="checkpoint"):
    torch.save({
        "epoch":                 epoch,
        "best_loss":             best_loss,
        "num_classes":           num_classes,
        "feat_dim":              feat_dim,
        "head_state_dict":       head.state_dict(),
        "relation_state_dict":   relation.state_dict(),
        "classifier_state_dict": teacher_d.classifier.state_dict(),
        "optimizer_state_dict":  optimizer.state_dict(),
        "scheduler_state_dict":  scheduler.state_dict(),
    }, path)
    print(f"   💾 {label} → {Path(path).name}  "
          f"(epoch={epoch}, loss={best_loss:.4f})")


def load_checkpoint(path, head, relation, teacher_d,
                    optimizer, scheduler, device):
    ckpt = torch.load(path, map_location=device)
    head.load_state_dict(ckpt["head_state_dict"])
    relation.load_state_dict(ckpt["relation_state_dict"])
    teacher_d.classifier.load_state_dict(ckpt["classifier_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    print(f"✅  Reprise depuis epoch {ckpt['epoch']}  "
          f"(meilleure loss = {ckpt['best_loss']:.4f})")
    return ckpt["epoch"] + 1, ckpt["best_loss"]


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
    dataset = FaceDatasetWithLabels(cfg["image_dir"], cfg["hr_size"], cfg["lr_size"])
    loader  = DataLoader(
        dataset, batch_size=cfg["batch_size"],
        shuffle=True, num_workers=cfg["num_workers"],
        pin_memory=(device == "cuda"),
    )
    num_classes = dataset.num_classes
    print(f"   {len(loader):,} batchs par époque\n")

    # Teacher T_d
    print("📦 Chargement T_d (ArcFace ONNX)...")
    onnx_path = find_onnx_model()
    if onnx_path is None:
        raise RuntimeError("❌ Fichier ONNX ArcFace introuvable.")
    teacher_d = ArcFaceONNX(onnx_path, num_classes=num_classes, device=device)
    teacher_d.classifier = teacher_d.classifier.to(device)
    print()

    # S_b gelé
    print("📦 Chargement S_b gelé...")
    ckpt_sb  = torch.load(cfg["backbone_path"], map_location=device)
    backbone = StudentBackbone(out_dim=ckpt_sb["out_dim"])
    backbone.load_state_dict(ckpt_sb["model_state_dict"])
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad = False
    backbone.to(device)
    print(f"   S_b gelé (out_dim={ckpt_sb['out_dim']})\n")

    # Modules entraînables
    print("🛠️  Création S_h + modules de relation...")
    head     = StudentHead(ckpt_sb["out_dim"], num_classes).to(device)
    relation = CrossResolutionRelation(ckpt_sb["out_dim"], 128).to(device)
    print(f"   Head     : {sum(p.numel() for p in head.parameters()):,} paramètres")
    print(f"   Relation : {sum(p.numel() for p in relation.parameters()):,} paramètres\n")

    # Optimiseur + scheduler
    params = (list(head.parameters())
              + list(relation.parameters())
              + list(teacher_d.classifier.parameters()))
    optimizer  = torch.optim.SGD(params, lr=cfg["lr"],
                                  momentum=0.9, weight_decay=1e-4)
    milestones = [cfg["epochs"] // 3, 2 * cfg["epochs"] // 3]
    scheduler  = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=milestones, gamma=0.1
    )

    save_path   = Path(cfg["save_path"])
    resume_path = Path(cfg["resume_path"])
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Reprise si checkpoint existe ──────────────────────────
    start_epoch = 1
    best_loss   = float("inf")

    if resume_path.exists():
        print(f"♻️  Checkpoint trouvé : {resume_path.name}")
        start_epoch, best_loss = load_checkpoint(
            resume_path, head, relation, teacher_d,
            optimizer, scheduler, device
        )
        print()
    else:
        print("🆕  Nouvel entraînement\n")

    if start_epoch > cfg["epochs"]:
        print(f"✅  Entraînement déjà terminé (epoch {start_epoch-1}/{cfg['epochs']})")
        return

    print(f"🚀 Epochs {start_epoch} → {cfg['epochs']}  "
          f"(Ctrl+C pour sauvegarder et arrêter)\n")

    # ── Gestion Ctrl+C ────────────────────────────────────────
    interrupted = False

    def handle_interrupt(sig, frame):
        nonlocal interrupted
        interrupted = True
        print("\n\n⚠️  Ctrl+C — sauvegarde en cours...")

    signal.signal(signal.SIGINT, handle_interrupt)

    # ── Boucle d'entraînement ─────────────────────────────────
    for epoch in range(start_epoch, cfg["epochs"] + 1):

        head.train()
        relation.train()
        teacher_d.classifier.train()

        tot = tot_cls = tot_kd = tot_rcd = 0.0
        nb  = 0

        for imgs_hr, imgs_lr, labels in loader:
            if interrupted:
                break

            imgs_lr = imgs_lr.to(device)
            labels  = labels.to(device)
            B       = imgs_hr.shape[0]
            if B < 4:
                continue

            feat_t   = teacher_d.get_features(imgs_hr)
            logits_t = teacher_d.get_logits(feat_t)

            with torch.no_grad():
                feat_s = backbone(imgs_lr)

            logits_s = head(feat_s)
            l_cls    = loss_cls(logits_s, labels)
            nc       = min(logits_s.shape[-1], logits_t.shape[-1])
            l_kd     = loss_kd(logits_s[:, :nc], logits_t[:, :nc])
            l_rcd    = relation(feat_t, feat_s)
            l_dis    = l_cls + 0.25 * l_kd + 4.0 * l_rcd

            optimizer.zero_grad()
            l_dis.backward()
            optimizer.step()

            tot     += l_dis.item()
            tot_cls += l_cls.item()
            tot_kd  += l_kd.item()
            tot_rcd += l_rcd.item()
            nb      += 1

        if nb == 0:
            if interrupted:
                break
            continue

        scheduler.step()

        avg     = tot     / nb
        avg_cls = tot_cls / nb
        avg_kd  = tot_kd  / nb
        avg_rcd = tot_rcd / nb
        lr_cur  = optimizer.param_groups[0]["lr"]

        # Affichage
        if epoch % 10 == 0 or epoch == start_epoch or epoch == 1:
            print(f"  Epoch [{epoch:>4}/{cfg['epochs']}]  "
                  f"L_dis={avg:.4f}  "
                  f"(cls={avg_cls:.4f} kd={avg_kd:.4f} rcd={avg_rcd:.4f})  "
                  f"lr={lr_cur:.6f}")

        # Meilleur modèle
        if avg < best_loss:
            best_loss = avg
            save_checkpoint(
                save_path, epoch, head, relation, teacher_d,
                optimizer, scheduler, best_loss,
                num_classes, ckpt_sb["out_dim"],
                label="meilleur modèle"
            )

        # Checkpoint périodique
        if epoch % cfg["save_every"] == 0:
            save_checkpoint(
                resume_path, epoch, head, relation, teacher_d,
                optimizer, scheduler, best_loss,
                num_classes, ckpt_sb["out_dim"],
                label=f"checkpoint epoch {epoch}"
            )

        # Ctrl+C → sauvegarder et quitter
        if interrupted:
            save_checkpoint(
                resume_path, epoch, head, relation, teacher_d,
                optimizer, scheduler, best_loss,
                num_classes, ckpt_sb["out_dim"],
                label="sauvegarde Ctrl+C"
            )
            print(f"\n✅  Arrêté proprement à l'epoch {epoch}/{cfg['epochs']}")
            print(f"   Relance : python scripts_perso/train_student_head.py")
            sys.exit(0)

    # Fin normale
    print(f"\n✅  Entraînement terminé !")
    print(f"   Meilleure L_dis : {best_loss:.4f}")
    print(f"   Modèle final    : {save_path}")


# ══════════════════════════════════════════════════════════════════
#  Script principal
# ══════════════════════════════════════════════════════════════════
if __name__ == "__main__":

    cfg = {
        # ── Chemins ────────────────────────────────────────────
        "image_dir":     "testdata_externe/lfw_pgdiff_ready",
        "backbone_path": "checkpoints/student_backbone.pth",
        "save_path":     "checkpoints/student_head.pth",        # meilleur modèle
        "resume_path":   "checkpoints/student_head_resume.pth", # reprise

        # ── Architecture ───────────────────────────────────────
        "hr_size":       112,
        "lr_size":       16,

        # ── Entraînement ───────────────────────────────────────
        "batch_size":    96,
        "epochs":        100,
        "lr":            0.05,
        "num_workers":   0,
        "save_every":    5,   # checkpoint toutes les 5 epochs

        # ── Device ─────────────────────────────────────────────
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }

    train(cfg)

    print("\n" + "─"*60)
    print("🎉  Pipeline GDRD complet !")
    print("➡️  Pour évaluer : python scripts_perso/evaluate_lfw.py")
    print("─"*60)