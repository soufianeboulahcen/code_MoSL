import json, os, sys
sys.path.insert(0, "/workspaces/code_MoSL")

BASE = "/workspaces/code_MoSL"

def nb(cells):
    return {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"}
        },
        "cells": cells
    }

def md(src):
    return {"cell_type": "markdown", "id": os.urandom(4).hex(), "metadata": {}, "source": src}

def code(src):
    return {"cell_type": "code", "id": os.urandom(4).hex(), "metadata": {},
            "execution_count": None, "outputs": [], "source": src}

cells = []

cells.append(md("""# SignLLM — Model Architecture
**Paper:** [SignLLM: Sign Language Production Large Language Models](https://arxiv.org/abs/2405.10718) (Fang et al., ICCV 2025)

This notebook implements the full SignLLM architecture (paper §4):

| Component | Description |
|---|---|
| `PositionalEncoding` | Sinusoidal PE (standard) |
| `TextEncoder` | AraBERT / mBERT + linear projection → hidden dim |
| `PoseDecoder` | Causal Transformer decoder, teacher forcing |
| `PriorityLearningChannel` | RL quality estimator |
| `SignLLM_MLSF` | Parallel Enc-Dec per language (§4.1) |
| `SignLLM_Prompt2LangGloss` | Language-attribute gloss tokens (§4.2) |

Three model sizes: **Base** (40 M), **Large** (120 M), **Super** (1 B).
"""))

cells.append(code("""# Cell 1 — Install dependencies
import subprocess, sys
for p in ["torch", "transformers", "sentencepiece", "einops", "tqdm", "matplotlib"]:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", p])
print("Ready.")
"""))

cells.append(code("""# Cell 2 — Imports & device
import math, os, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from tqdm import tqdm

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")
"""))

cells.append(md("## 1 — Hyperparameter Configurations\n\nPaper Table 1: three model sizes defined by `d_model` and layer counts."))

cells.append(code("""# Cell 3 — Model configs (paper Table 1)
MODEL_CONFIGS = {
    "Base": {
        "d_model":    256,
        "n_heads":    4,
        "n_enc":      2,
        "n_dec":      2,
        "ffn_dim":    512,
        "dropout":    0.1,
        "max_seq":    150,
        "pose_dim":   150,   # 50 kp × 3 coords
        "approx_params": "40M",
    },
    "Large": {
        "d_model":    512,
        "n_heads":    8,
        "n_enc":      4,
        "n_dec":      4,
        "ffn_dim":    2048,
        "dropout":    0.1,
        "max_seq":    150,
        "pose_dim":   150,
        "approx_params": "120M",
    },
    "Super": {
        "d_model":    1024,
        "n_heads":    16,
        "n_enc":      6,
        "n_dec":      6,
        "ffn_dim":    4096,
        "dropout":    0.1,
        "max_seq":    150,
        "pose_dim":   150,
        "approx_params": "1B",
    },
}

# Active config — change to "Large" or "Super" as needed
CFG = MODEL_CONFIGS["Base"]
print("Active config:", json.dumps({k: v for k, v in CFG.items()}, indent=2))
"""))

cells.append(md("## 2 — Building Blocks"))

cells.append(code("""# Cell 4 — Positional Encoding
class PositionalEncoding(nn.Module):
    \"\"\"Standard sinusoidal positional encoding (Vaswani et al. 2017).\"\"\"

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe  = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))   # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        return self.dropout(x + self.pe[:, : x.size(1)])


# Quick sanity check
_pe = PositionalEncoding(256, max_len=200)
_x  = torch.zeros(2, 50, 256)
assert _pe(_x).shape == (2, 50, 256)
print("PositionalEncoding OK")
"""))

cells.append(code("""# Cell 5 — Text Encoder (AraBERT / mBERT backbone)
from transformers import AutoTokenizer, AutoModel

class TextEncoder(nn.Module):
    \"\"\"
    Multilingual text encoder.
    Uses aubmindlab/bert-base-arabertv2 for Arabic/MoSL;
    falls back to bert-base-multilingual-cased for other languages.

    Projects BERT hidden states to d_model via a linear layer.
    Paper §4: encoder hidden dim matches decoder d_model.
    \"\"\"

    LANG_MODELS = {
        "ar":  "aubmindlab/bert-base-arabertv2",
        "de":  "bert-base-multilingual-cased",
        "en":  "bert-base-multilingual-cased",
        "fr":  "bert-base-multilingual-cased",
        "it":  "bert-base-multilingual-cased",
        "es":  "bert-base-multilingual-cased",
        "ko":  "bert-base-multilingual-cased",
        "tr":  "bert-base-multilingual-cased",
        "mul": "bert-base-multilingual-cased",   # multilingual default
    }

    def __init__(self, d_model: int, lang: str = "ar", freeze_bert: bool = True):
        super().__init__()
        model_name = self.LANG_MODELS.get(lang, self.LANG_MODELS["mul"])
        print(f"  Loading tokenizer/model: {model_name}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.bert      = AutoModel.from_pretrained(model_name)

        if freeze_bert:
            for p in self.bert.parameters():
                p.requires_grad = False

        bert_dim = self.bert.config.hidden_size   # 768 for base models
        self.proj = nn.Linear(bert_dim, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, texts: list[str], device) -> torch.Tensor:
        \"\"\"
        Args:
            texts: list of B strings
        Returns:
            (B, T_text, d_model) — token-level features
        \"\"\"
        enc = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128,
        ).to(device)

        with torch.no_grad() if not self.training else torch.enable_grad():
            out = self.bert(**enc)

        hidden = out.last_hidden_state   # (B, T_text, 768)
        return self.norm(self.proj(hidden))   # (B, T_text, d_model)


print("TextEncoder defined.")
"""))

cells.append(code("""# Cell 6 — Priority Learning Channel (PLC)
class PriorityLearningChannel(nn.Module):
    \"\"\"
    PLC module (paper §4.3, Fig. 3).

    Computes a quality score q ∈ (0,1) per sample from encoder features.
    Used to weight the RL loss: high-quality samples get lower penalty.

    Architecture: mean-pool encoder output → 2-layer MLP → sigmoid.
    \"\"\"

    def __init__(self, d_model: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, enc_out: torch.Tensor) -> torch.Tensor:
        \"\"\"
        Args:
            enc_out: (B, T, d_model)
        Returns:
            quality score: (B, 1)
        \"\"\"
        pooled = enc_out.mean(dim=1)   # (B, d_model)
        return self.mlp(pooled)        # (B, 1)


print("PriorityLearningChannel defined.")
"""))

cells.append(code("""# Cell 7 — Pose Decoder
class PoseDecoder(nn.Module):
    \"\"\"
    Causal Transformer decoder for pose sequence generation (paper §4).

    At each step t, attends to:
      - Previous pose tokens (self-attention, causal mask)
      - Text encoder output (cross-attention)

    Output: pose vector of dimension pose_dim (150 = 50 kp × 3 coords).
    \"\"\"

    def __init__(
        self,
        d_model:  int,
        n_heads:  int,
        n_layers: int,
        ffn_dim:  int,
        pose_dim: int,
        max_seq:  int,
        dropout:  float = 0.1,
    ):
        super().__init__()
        self.pose_dim = pose_dim
        self.d_model  = d_model

        # Project pose vectors into model dimension
        self.pose_embed = nn.Linear(pose_dim, d_model)
        self.pos_enc    = PositionalEncoding(d_model, max_len=max_seq + 2, dropout=dropout)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True,   # Pre-LN for stability
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=n_layers)
        self.norm     = nn.LayerNorm(d_model)

        # Output head: d_model → pose_dim
        self.out_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, pose_dim),
        )

    @staticmethod
    def _causal_mask(seq_len: int, device) -> torch.Tensor:
        \"\"\"Upper-triangular mask to prevent attending to future tokens.\"\"\"
        return torch.triu(
            torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1
        )

    def forward(
        self,
        tgt_poses:  torch.Tensor,   # (B, T_tgt, pose_dim)  — teacher-forced targets
        memory:     torch.Tensor,   # (B, T_src, d_model)   — encoder output
        tgt_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        \"\"\"Returns predicted poses (B, T_tgt, pose_dim).\"\"\"
        B, T, _ = tgt_poses.shape

        tgt_emb  = self.pose_embed(tgt_poses)   # (B, T, d_model)
        tgt_emb  = self.pos_enc(tgt_emb)

        causal   = self._causal_mask(T, tgt_poses.device)
        dec_out  = self.decoder(
            tgt_emb, memory,
            tgt_mask=causal,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )
        dec_out  = self.norm(dec_out)
        return self.out_proj(dec_out)   # (B, T, pose_dim)


print("PoseDecoder defined.")
"""))

cells.append(md("## 3 — MLSF Mode (Multi-Language Switching Framework)\n\nPaper §4.1: one independent Enc-Dec group per language. During inference, the appropriate group is selected based on the target language."))

cells.append(code("""# Cell 8 — SignLLM MLSF
class SignLLM_MLSF(nn.Module):
    \"\"\"
    Multi-Language Switching Framework (paper §4.1).

    Contains one (TextEncoder, PoseDecoder) pair per language.
    All decoders share the same PLC module.

    Args:
        languages: list of language codes, e.g. ['ar', 'en', 'de']
        cfg:       model hyperparameter dict
    \"\"\"

    def __init__(self, languages: list[str], cfg: dict):
        super().__init__()
        self.languages = languages
        self.cfg       = cfg
        d = cfg["d_model"]

        # One encoder per language
        self.encoders = nn.ModuleDict({
            lang: TextEncoder(d, lang=lang, freeze_bert=True)
            for lang in languages
        })

        # One decoder per language
        self.decoders = nn.ModuleDict({
            lang: PoseDecoder(
                d_model=d,
                n_heads=cfg["n_heads"],
                n_layers=cfg["n_dec"],
                ffn_dim=cfg["ffn_dim"],
                pose_dim=cfg["pose_dim"],
                max_seq=cfg["max_seq"],
                dropout=cfg["dropout"],
            )
            for lang in languages
        })

        # Shared PLC
        self.plc = PriorityLearningChannel(d)

    def forward(
        self,
        texts:     list[str],
        tgt_poses: torch.Tensor,   # (B, T, pose_dim)
        lang:      str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        \"\"\"
        Returns:
            pred_poses: (B, T, pose_dim)
            plc_score:  (B, 1)
        \"\"\"
        assert lang in self.languages, f"Unknown language: {lang}"
        device  = tgt_poses.device
        memory  = self.encoders[lang](texts, device)   # (B, T_src, d_model)
        preds   = self.decoders[lang](tgt_poses, memory)
        score   = self.plc(memory)
        return preds, score

    def generate(
        self,
        texts:     list[str],
        lang:      str,
        n_frames:  int,
        device,
    ) -> torch.Tensor:
        \"\"\"
        Autoregressive inference — no teacher forcing.
        Returns (B, n_frames, pose_dim).
        \"\"\"
        self.eval()
        B      = len(texts)
        memory = self.encoders[lang](texts, device)

        # Start token: zeros
        generated = torch.zeros(B, 1, self.cfg["pose_dim"], device=device)

        with torch.no_grad():
            for _ in range(n_frames - 1):
                pred  = self.decoders[lang](generated, memory)
                next_ = pred[:, -1:, :]   # last predicted frame
                generated = torch.cat([generated, next_], dim=1)

        return generated   # (B, n_frames, pose_dim)


print("SignLLM_MLSF defined.")
"""))

cells.append(md("## 4 — Prompt2LangGloss Mode\n\nPaper §4.2: a single Enc-Dec with language-attribute markers prepended to gloss tokens. Format: `[LANG_CODE] gloss1 gloss2 ...`"))

cells.append(code("""# Cell 9 — Language attribute embedding
class LangAttributeEmbedding(nn.Module):
    \"\"\"
    Learnable language-attribute token prepended to the text sequence.
    Paper §4.2: Vt variable — encodes language identity.
    \"\"\"

    LANG2IDX = {
        "asl": 0, "gsl": 1, "dsgs": 2, "lsf-ch": 3,
        "lis-ch": 4, "lsa": 5, "ksl": 6, "tsl": 7,
        "ar": 8,   # MoSL (Arabic)
    }

    def __init__(self, d_model: int, n_langs: int = 9):
        super().__init__()
        self.embed = nn.Embedding(n_langs, d_model)

    def forward(self, lang_codes: list[str]) -> torch.Tensor:
        \"\"\"Returns (B, 1, d_model) language token.\"\"\"
        idxs = torch.tensor(
            [self.LANG2IDX.get(lc.lower(), 8) for lc in lang_codes],
            dtype=torch.long,
        )
        return self.embed(idxs).unsqueeze(1)   # (B, 1, d_model)


print("LangAttributeEmbedding defined.")
"""))

cells.append(code("""# Cell 10 — SignLLM Prompt2LangGloss
class SignLLM_Prompt2LangGloss(nn.Module):
    \"\"\"
    Prompt2LangGloss mode (paper §4.2).

    Single shared encoder + decoder.
    Language identity is injected via a prepended language-attribute token.
    Supports question-style prompts: 'How do you sign X in ASL?'

    Paper §4.2 formula: Xu = f(Vt, gloss_tokens)
    \"\"\"

    def __init__(self, cfg: dict, lang: str = "mul"):
        super().__init__()
        d = cfg["d_model"]

        self.encoder  = TextEncoder(d, lang=lang, freeze_bert=True)
        self.lang_emb = LangAttributeEmbedding(d)
        self.decoder  = PoseDecoder(
            d_model=d,
            n_heads=cfg["n_heads"],
            n_layers=cfg["n_dec"],
            ffn_dim=cfg["ffn_dim"],
            pose_dim=cfg["pose_dim"],
            max_seq=cfg["max_seq"],
            dropout=cfg["dropout"],
        )
        self.plc  = PriorityLearningChannel(d)
        self.cfg  = cfg

    def forward(
        self,
        texts:      list[str],
        lang_codes: list[str],
        tgt_poses:  torch.Tensor,   # (B, T, pose_dim)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = tgt_poses.device

        # Encode text
        text_feat = self.encoder(texts, device)          # (B, T_src, d_model)

        # Prepend language attribute token
        lang_tok  = self.lang_emb(lang_codes).to(device) # (B, 1, d_model)
        memory    = torch.cat([lang_tok, text_feat], dim=1)  # (B, T_src+1, d_model)

        preds = self.decoder(tgt_poses, memory)
        score = self.plc(memory)
        return preds, score

    def generate(
        self,
        texts:      list[str],
        lang_codes: list[str],
        n_frames:   int,
        device,
    ) -> torch.Tensor:
        self.eval()
        B      = len(texts)
        text_f = self.encoder(texts, device)
        lang_t = self.lang_emb(lang_codes).to(device)
        memory = torch.cat([lang_t, text_f], dim=1)

        generated = torch.zeros(B, 1, self.cfg["pose_dim"], device=device)
        with torch.no_grad():
            for _ in range(n_frames - 1):
                pred      = self.decoder(generated, memory)
                generated = torch.cat([generated, pred[:, -1:]], dim=1)

        return generated


print("SignLLM_Prompt2LangGloss defined.")
"""))

cells.append(md("## 5 — Parameter Count & Architecture Summary"))

cells.append(code("""# Cell 11 — Parameter counts for all model sizes
def count_params(model):
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

print("=" * 60)
print(f"{'Config':<10} {'Mode':<25} {'Total':>12} {'Trainable':>12}")
print("=" * 60)

for size, cfg in MODEL_CONFIGS.items():
    for mode_name, ModelClass, kwargs in [
        ("MLSF(ar)",         SignLLM_MLSF,             {"languages": ["ar"], "cfg": cfg}),
        ("MLSF(ar+en+de)",   SignLLM_MLSF,             {"languages": ["ar","en","de"], "cfg": cfg}),
        ("Prompt2LangGloss", SignLLM_Prompt2LangGloss, {"cfg": cfg}),
    ]:
        try:
            m = ModelClass(**kwargs)
            tot, tr = count_params(m)
            print(f"{size:<10} {mode_name:<25} {tot:>12,} {tr:>12,}")
            del m
        except Exception as e:
            print(f"{size:<10} {mode_name:<25} ERROR: {e}")
print("=" * 60)
"""))

cells.append(code("""# Cell 12 — Architecture diagram (text)
arch = \"\"\"
SignLLM Architecture (paper §4)
═══════════════════════════════════════════════════════

  MLSF Mode                    Prompt2LangGloss Mode
  ─────────────────────        ──────────────────────────
  Text_lang1 ──► Enc_1 ─┐      Prompt ──► mBERT Encoder
  Text_lang2 ──► Enc_2 ─┤      [LANG] ──► LangAttrEmbed
  ...                   │               ↓
  Text_langN ──► Enc_N ─┘      Memory = [lang_tok | text_feat]
         ↓                               ↓
  Select by language            Shared PoseDecoder
         ↓                               ↓
  Dec_selected                  Pose Sequence (T, 150)
         ↓
  Pose Sequence (T, 150)

  Both modes share:
  ─────────────────
  PoseDecoder: causal Transformer decoder
    - pose_embed: Linear(150 → d_model)
    - PositionalEncoding
    - N × TransformerDecoderLayer (Pre-LN, batch_first)
    - out_proj: Linear(d_model → 150)

  PLC: mean_pool → MLP(d_model → d/2 → 1) → Sigmoid
    - quality score q ∈ (0,1) per sample
    - used to weight RL loss (see signllm_rl_training.ipynb)

  Model sizes:
    Base  (40M):  d=256,  heads=4,  enc/dec=2, ffn=512
    Large (120M): d=512,  heads=8,  enc/dec=4, ffn=2048
    Super (1B):   d=1024, heads=16, enc/dec=6, ffn=4096
\"\"\"
print(arch)
"""))

cells.append(md("## 6 — Dummy Forward Pass Verification"))

cells.append(code("""# Cell 13 — Verify MLSF forward pass (no BERT download needed for shape check)
# We mock the TextEncoder to avoid downloading BERT weights in this cell.

class MockTextEncoder(nn.Module):
    \"\"\"Replaces BERT with a random projection for shape testing.\"\"\"
    def __init__(self, d_model):
        super().__init__()
        self.proj = nn.Linear(32, d_model)
    def forward(self, texts, device):
        B = len(texts)
        x = torch.randn(B, 10, 32, device=device)
        return self.proj(x)

# Patch TextEncoder for this test
_orig = TextEncoder
TextEncoder = MockTextEncoder

cfg = MODEL_CONFIGS["Base"]
B, T, D = 2, 20, cfg["pose_dim"]

# MLSF
mlsf = SignLLM_MLSF(languages=["ar", "en"], cfg=cfg)
# Replace encoders with mocks
for lang in mlsf.encoders:
    mlsf.encoders[lang] = MockTextEncoder(cfg["d_model"])

tgt = torch.randn(B, T, D)
preds, score = mlsf(["مرحبا", "hello"], tgt, lang="ar")
print(f"MLSF  — preds: {preds.shape}, score: {score.shape}")
assert preds.shape == (B, T, D)
assert score.shape == (B, 1)

# Prompt2LangGloss
p2lg = SignLLM_Prompt2LangGloss(cfg=cfg)
p2lg.encoder = MockTextEncoder(cfg["d_model"])
preds2, score2 = p2lg(["مرحبا", "hello"], ["ar", "en"], tgt)
print(f"P2LG  — preds: {preds2.shape}, score: {score2.shape}")
assert preds2.shape == (B, T, D)

# Restore
TextEncoder = _orig
print("All shape checks passed.")
"""))

cells.append(code("""# Cell 14 — Autoregressive generation demo (mock)
mlsf_gen = SignLLM_MLSF(languages=["ar"], cfg=MODEL_CONFIGS["Base"])
for lang in mlsf_gen.encoders:
    mlsf_gen.encoders[lang] = MockTextEncoder(cfg["d_model"])

generated = mlsf_gen.generate(
    texts=["السماء زرقاء"],
    lang="ar",
    n_frames=30,
    device=torch.device("cpu"),
)
print(f"Generated pose sequence shape: {generated.shape}")
# Expected: (1, 30, 150)

# Visualize first 8 frames
fig, axes = plt.subplots(1, 8, figsize=(16, 2))
for i, ax in enumerate(axes):
    frame = generated[0, i * 3].detach().numpy().reshape(50, 3)
    ax.scatter(frame[:8,  0], -frame[:8,  1], s=20, c="royalblue")
    ax.scatter(frame[8:29, 0], -frame[8:29, 1], s=10, c="green")
    ax.scatter(frame[29:,  0], -frame[29:,  1], s=10, c="tomato")
    ax.set_title(f"t={i*3}", fontsize=7)
    ax.axis("off")
plt.suptitle("Autoregressive generation (random weights — for shape demo)", fontsize=9)
plt.tight_layout()
plt.savefig("output/architecture_demo.png", dpi=120)
plt.show()
"""))

cells.append(code("""# Cell 15 — Save model configs to JSON
import json
from pathlib import Path

out = Path("output")
out.mkdir(exist_ok=True)

with open(out / "model_configs.json", "w") as f:
    json.dump(MODEL_CONFIGS, f, indent=2)

print("Saved output/model_configs.json")
print("\\nNext: signllm_rl_training.ipynb")
"""))

cells.append(md("""## Summary

| Component | Class | Paper ref |
|---|---|---|
| Positional encoding | `PositionalEncoding` | §4 |
| Text encoder | `TextEncoder` | §4 |
| Pose decoder | `PoseDecoder` | §4 |
| Quality estimator | `PriorityLearningChannel` | §4.3 |
| MLSF mode | `SignLLM_MLSF` | §4.1 |
| Prompt2LangGloss | `SignLLM_Prompt2LangGloss` | §4.2 |

Next: **`signllm_rl_training.ipynb`** — RL Loss + PLC training loop.
"""))

with open(os.path.join(BASE, "signllm_model_architecture.ipynb"), "w") as f:
    json.dump(nb(cells), f, indent=1, ensure_ascii=False)
print("NB2 written")
