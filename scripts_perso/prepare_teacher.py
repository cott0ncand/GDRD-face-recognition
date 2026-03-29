"""
prepare_teacher.py
==================
ÉTAPE 1 — Extraction des features du teacher génératif T_g
Conforme à l'article GDRD (arXiv:2409.06371).

ENTRÉE  : lfw_pgdiff_ready/  (images 512×512 déjà alignées, dossier plat)
SORTIE  : features_pgdiff/   (un fichier _feat.pt par image)

USAGE :
    python scripts_perso/prepare_teacher.py
"""

import math
import torch
import torch.nn as nn
from pathlib import Path
from torchvision import transforms
from PIL import Image


# ══════════════════════════════════════════════════════════════════
#  Embedding sinusoïdal
# ══════════════════════════════════════════════════════════════════
def sinusoidal_embedding(timesteps, dim, max_period=10000):
    half  = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(half, dtype=torch.float32, device=timesteps.device)
        / half
    )
    args = timesteps[:, None].float() * freqs[None]
    emb  = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


# ══════════════════════════════════════════════════════════════════
#  Blocs élémentaires du UNet PGDiff
# ══════════════════════════════════════════════════════════════════
class GroupNorm32(nn.GroupNorm):
    def forward(self, x):
        return super().forward(x.float()).type(x.dtype)

def norm(ch):
    return GroupNorm32(32, ch)

class ResBlock(nn.Module):
    def __init__(self, in_ch, emb_ch, out_ch):
        super().__init__()
        self.in_layers = nn.Sequential(
            norm(in_ch), nn.SiLU(),
            nn.Conv2d(in_ch, out_ch, 3, padding=1)
        )
        self.emb_layers = nn.Sequential(
            nn.SiLU(), nn.Linear(emb_ch, out_ch * 2)
        )
        self.out_layers = nn.Sequential(
            norm(out_ch), nn.SiLU(),
            nn.Dropout(0.0),
            nn.Conv2d(out_ch, out_ch, 3, padding=1)
        )
        self.skip_connection = (nn.Conv2d(in_ch, out_ch, 1)
                                if in_ch != out_ch else nn.Identity())

    def forward(self, x, emb):
        h = self.in_layers(x)
        e = self.emb_layers(emb)
        while len(e.shape) < len(h.shape):
            e = e[..., None]
        scale, shift = e.chunk(2, dim=1)
        h = self.out_layers[0](h) * (1 + scale) + shift
        h = self.out_layers[1:](h)
        return self.skip_connection(x) + h

class AttentionBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.norm     = norm(ch)
        self.qkv      = nn.Conv1d(ch, ch * 3, 1)
        self.proj_out = nn.Conv1d(ch, ch, 1)

    def forward(self, x, emb=None):
        b, c, *hw = x.shape
        h   = self.norm(x).reshape(b, c, -1)
        qkv = self.qkv(h)
        q, k, v = qkv.chunk(3, dim=1)
        scale = 1 / math.sqrt(math.sqrt(c))
        w = torch.einsum("bct,bcs->bts", q * scale, k * scale)
        w = torch.softmax(w.float(), dim=-1).type(w.dtype)
        h = torch.einsum("bts,bcs->bct", w, v)
        h = self.proj_out(h)
        return (x.reshape(b, c, -1) + h).reshape(b, c, *hw)

class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.op = nn.Conv2d(ch, ch, 3, stride=2, padding=1)
    def forward(self, x, emb=None):
        return self.op(x)

class Seq(nn.Sequential):
    def forward(self, x, emb):
        for layer in self:
            if isinstance(layer, (ResBlock, AttentionBlock, Downsample)):
                x = layer(x, emb)
            else:
                x = layer(x)
        return x


# ══════════════════════════════════════════════════════════════════
#  Construction de l'encodeur depuis les poids du checkpoint
# ══════════════════════════════════════════════════════════════════
def build_encoder_from_weights(weights):
    print("🔨 Construction de l'encodeur T_g...")
    model_ch = weights["input_blocks.0.0.weight"].shape[0]
    emb_ch   = weights["time_embed.2.weight"].shape[0]
    print(f"   model_channels={model_ch}  emb_channels={emb_ch}")

    time_embed = nn.Sequential(
        nn.Linear(model_ch, emb_ch), nn.SiLU(), nn.Linear(emb_ch, emb_ch),
    )

    block_ids = sorted(set(
        int(k.split(".")[1]) for k in weights if k.startswith("input_blocks.")
    ))
    input_blocks = nn.ModuleList()
    for i in block_ids:
        pfx   = f"input_blocks.{i}."
        bkeys = {k[len(pfx):]: v for k, v in weights.items() if k.startswith(pfx)}
        sub_ids = sorted(set(int(k.split(".")[0]) for k in bkeys))
        layers  = []
        for j in sub_ids:
            sp = f"{j}."
            sk = {k[len(sp):]: v for k, v in bkeys.items() if k.startswith(sp)}
            if "op.weight" in sk:
                layers.append(Downsample(sk["op.weight"].shape[0]))
            elif "in_layers.2.weight" in sk:
                layers.append(ResBlock(
                    sk["in_layers.2.weight"].shape[1], emb_ch,
                    sk["in_layers.2.weight"].shape[0]
                ))
            elif "norm.weight" in sk and "qkv.weight" in sk:
                layers.append(AttentionBlock(sk["norm.weight"].shape[0]))
        if i == 0:
            input_blocks.append(Seq(nn.Conv2d(3, model_ch, 3, padding=1)))
        elif layers:
            input_blocks.append(Seq(*layers))

    mid_keys = {k[len("middle_block."):]: v
                for k, v in weights.items() if k.startswith("middle_block.")}
    mid_ids  = sorted(set(int(k.split(".")[0]) for k in mid_keys))
    mid_layers = []
    for j in mid_ids:
        sp = f"{j}."
        sk = {k[len(sp):]: v for k, v in mid_keys.items() if k.startswith(sp)}
        if "in_layers.2.weight" in sk:
            mid_layers.append(ResBlock(
                sk["in_layers.2.weight"].shape[1], emb_ch,
                sk["in_layers.2.weight"].shape[0]
            ))
        elif "norm.weight" in sk:
            mid_layers.append(AttentionBlock(sk["norm.weight"].shape[0]))
    middle_block = Seq(*mid_layers)

    class PGDiffEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.model_channels = model_ch
            self.time_embed     = time_embed
            self.input_blocks   = input_blocks
            self.middle_block   = middle_block

        def forward(self, x, timesteps=None):
            if timesteps is None:
                timesteps = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
            t_emb = sinusoidal_embedding(timesteps, self.model_channels)
            emb   = self.time_embed(t_emb)
            hs    = []
            h     = x
            for block in self.input_blocks:
                h = block(h, emb)
                hs.append(h)
            return hs[-1].mean(dim=[2, 3])   # [B, 512]

    encoder = PGDiffEncoder()
    enc_w   = {k: v for k, v in weights.items()
               if k.startswith(("time_embed.", "input_blocks.", "middle_block."))}
    missing, _ = encoder.load_state_dict(enc_w, strict=False)
    if len(missing) == 0:
        print("✅  Poids chargés PARFAITEMENT (0 clé manquante)")
    else:
        print(f"⚠️  {len(missing)} clés manquantes")
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False
    print("🔒  Encodeur T_g gelé")
    return encoder


def load_weights(checkpoint_path):
    path = Path(checkpoint_path)
    print(f"📂 {path}  ({path.stat().st_size/1024/1024:.1f} MB)")
    print("🔄 Chargement des poids...")
    raw = torch.load(path, map_location="cpu")
    weights = {
        (k[len("module."):] if k.startswith("module.") else k): v
        for k, v in raw.items()
    }
    print(f"   → {len(weights)} clés chargées")
    return weights


# ══════════════════════════════════════════════════════════════════
#  Script principal
# ══════════════════════════════════════════════════════════════════
if __name__ == "__main__":

    # ─── Configuration ──────────────────────────────────────────
    CHECKPOINT = "models/iddpm_ffhq512_ema500000.pth"
    IMAGE_DIR  = "testdata_externe/lfw_pgdiff_ready"  # dossier PLAT
    OUTPUT_DIR = Path("features_pgdiff")
    IMAGE_SIZE = 16      # résolution LR (article GDRD Section III)
    BATCH_SIZE = 32      # images traitées en parallèle
    DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
    # ────────────────────────────────────────────────────────────

    print(f"\n{'='*58}")
    print(f"  GDRD Étape 1 — Extraction features T_g")
    print(f"{'='*58}")
    print(f"  Device     : {DEVICE}")
    print(f"  Images     : {IMAGE_DIR}")
    print(f"  Résolution : {IMAGE_SIZE}×{IMAGE_SIZE}")
    print(f"  Batch size : {BATCH_SIZE}")
    print(f"{'='*58}\n")

    # 1. Charger le teacher T_g
    weights = load_weights(CHECKPOINT)
    teacher = build_encoder_from_weights(weights)
    teacher.to(DEVICE)
    del weights

    # 2. Collecter toutes les images (dossier plat)
    image_dir  = Path(IMAGE_DIR)
    all_images = sorted(
        list(image_dir.glob("*.jpg"))
        + list(image_dir.glob("*.png"))
        + list(image_dir.glob("*.jpeg"))
    )
    print(f"\n📁 {len(all_images):,} images trouvées dans {IMAGE_DIR}")

    if len(all_images) == 0:
        raise RuntimeError(f"❌ Aucune image dans {IMAGE_DIR}")

    # 3. Créer dossier de sortie
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 4. Reprise : ignorer les images déjà traitées
    already = set(p.stem.replace("_feat", "") for p in OUTPUT_DIR.glob("*_feat.pt"))
    todo    = [p for p in all_images if p.stem not in already]
    print(f"   → {len(already):,} déjà extraites, {len(todo):,} restantes\n")

    if len(todo) == 0:
        print("✅  Toutes les features sont déjà extraites !")
    else:
        transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

        errors = []
        for start in range(0, len(todo), BATCH_SIZE):
            batch_paths = todo[start:start + BATCH_SIZE]
            imgs, valids = [], []

            for p in batch_paths:
                try:
                    imgs.append(transform(Image.open(p).convert("RGB")))
                    valids.append(p)
                except Exception as e:
                    errors.append((p, str(e)))

            if not imgs:
                continue

            batch = torch.stack(imgs).to(DEVICE)
            with torch.no_grad():
                feats = teacher(batch).cpu()   # [B, 512]

            for i, p in enumerate(valids):
                torch.save(feats[i].unsqueeze(0),
                           OUTPUT_DIR / f"{p.stem}_feat.pt")

            done = len(already) + start + len(imgs)
            pct  = done / len(all_images) * 100
            print(f"  [{done:>6,}/{len(all_images):,}]  {pct:5.1f}%"
                  f"  — {valids[-1].name}")

        if errors:
            print(f"\n⚠️  {len(errors)} images ignorées")

    nb = len(list(OUTPUT_DIR.glob("*_feat.pt")))
    print(f"\n🏁 Terminé !  {nb:,} fichiers .pt dans {OUTPUT_DIR}/")
    print("─"*58)
    print("➡️  Lance maintenant : train_student_backbone.py")
    print("─"*58)