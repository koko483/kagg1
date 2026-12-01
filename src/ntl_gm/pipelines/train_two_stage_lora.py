"""Two-Stage Multi-Backbone Causal LLM LoRA Training Pipeline (GPU).

Stage 1: Pre-train LoRA + Multi-Depth Attention-Sink-Masked Head on domain-aligned external pool.
Stage 2: Fine-tune on official train.csv using leak-free 5-fold Prompt-Grouped CV,
         saving fold checkpoints + OOF probability matrices for Grandmaster ensembling.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from ntl_gm.constants import LABEL_TO_ID, NUM_CLASSES
from ntl_gm.data.domain_align import prepare_external_pool
from ntl_gm.data.splits import make_prompt_grouped_folds
from ntl_gm.metrics import evaluate_predictions
from ntl_gm.models.llm_lora import CausalLLMAuthorshipClassifier, LoRABackboneConfig


def _build_lora_model(cfg: LoRABackboneConfig, load_in_4bit: bool = False):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel, BitsAndBytesConfig

    bnb_cfg = None
    if load_in_4bit:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    base = AutoModel.from_pretrained(
        cfg.model_name_or_path,
        torch_dtype=torch.bfloat16 if not load_in_4bit else None,
        quantization_config=bnb_cfg,
        trust_remote_code=True,
    )
    if hasattr(base, "gradient_checkpointing_enable"):
        base.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    base = get_peft_model(base, lora_cfg)
    return CausalLLMAuthorshipClassifier(base, cfg)


def train_two_stage(
    model_path: str,
    train_csv: str,
    output_dir: str,
    test_csv: Optional[str] = None,
    external_parquet: Optional[str] = None,
    truncate_layers: int = 24,
    max_length: int = 384,
    batch_size: int = 8,
    lr_stage1: float = 1.5e-4,
    lr_stage2: float = 5e-5,
    epochs_stage1: int = 1,
    epochs_stage2: int = 3,
    load_in_4bit: bool = False,
    seed: int = 42,
) -> None:
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    class TextDataset(Dataset):
        def __init__(self, texts: list[str], labels: Optional[np.ndarray] = None):
            self.texts = texts
            self.labels = labels

        def __len__(self) -> int:
            return len(self.texts)

        def __getitem__(self, idx: int) -> dict:
            enc = tokenizer(
                self.texts[idx],
                truncation=True,
                max_length=max_length,
                padding="max_length",
                return_tensors="pt",
            )
            item = {k: v.squeeze(0) for k, v in enc.items()}
            if self.labels is not None:
                item["labels"] = torch.tensor(int(self.labels[idx]), dtype=torch.long)
            return item

    train_df = pd.read_csv(train_csv)
    y, _, splits = make_prompt_grouped_folds(train_df, n_splits=5, seed=seed)
    official_texts = set(train_df["text"].astype(str).tolist())

    cfg = LoRABackboneConfig(
        model_name_or_path=model_path,
        truncate_layers=truncate_layers,
        pool_last_k_layers=8,
        mask_attention_sink=True,
    )

    stage1_ckpt = out_dir / "stage1_pretrained.pt"
    if external_parquet and not stage1_ckpt.exists():
        print(f"[Stage 1] Loading & domain-aligning external pool: {external_parquet}")
        ext_raw = pd.read_parquet(external_parquet)
        ext_df = prepare_external_pool(ext_raw, official_texts=official_texts, seed=seed)
        ext_y = ext_df["model"].map(LABEL_TO_ID).to_numpy(dtype=int)
        ds1 = TextDataset(ext_df["text"].tolist(), ext_y)
        dl1 = DataLoader(ds1, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)

        model = _build_lora_model(cfg, load_in_4bit=load_in_4bit).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr_stage1, weight_decay=0.01)
        sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=50, num_training_steps=len(dl1) * epochs_stage1)

        model.train()
        for ep in range(epochs_stage1):
            for batch in dl1:
                opt.zero_grad(set_to_none=True)
                out = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    labels=batch["labels"].to(device),
                )
                out["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
        torch.save(model.state_dict(), stage1_ckpt)
        print(f"[Stage 1] Saved checkpoint -> {stage1_ckpt}")

    # Stage 2: 5-Fold Prompt-Grouped Fine-Tuning on Official train.csv
    oof_probs = np.zeros((len(train_df), NUM_CLASSES), dtype=np.float64)
    texts = train_df["text"].astype(str).tolist()
    test_df = pd.read_csv(test_csv) if test_csv and Path(test_csv).exists() else None
    test_probs = np.zeros((len(test_df), NUM_CLASSES), dtype=np.float64) if test_df is not None else None
    dl_te = (
        DataLoader(TextDataset(test_df["text"].astype(str).tolist()), batch_size=batch_size * 2, shuffle=False, num_workers=2)
        if test_df is not None
        else None
    )

    for fold, (tr_idx, va_idx) in enumerate(splits):
        print(f"\n[Stage 2 | Fold {fold}] Fine-tuning on {len(tr_idx)} official passages...")
        model = _build_lora_model(cfg, load_in_4bit=load_in_4bit).to(device)
        if stage1_ckpt.exists():
            model.load_state_dict(torch.load(stage1_ckpt, map_location=device), strict=False)

        ds_tr = TextDataset([texts[i] for i in tr_idx], y[tr_idx])
        ds_va = TextDataset([texts[i] for i in va_idx], y[va_idx])
        dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
        dl_va = DataLoader(ds_va, batch_size=batch_size * 2, shuffle=False, num_workers=2, pin_memory=True)

        opt = torch.optim.AdamW(model.parameters(), lr=lr_stage2, weight_decay=0.01)
        sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=20, num_training_steps=len(dl_tr) * epochs_stage2)

        best_ba = -1.0
        best_probs = None
        for ep in range(epochs_stage2):
            model.train()
            for batch in dl_tr:
                opt.zero_grad(set_to_none=True)
                out = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    labels=batch["labels"].to(device),
                )
                out["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()

            model.eval()
            va_logits = []
            with torch.no_grad():
                for batch in dl_va:
                    out = model(
                        input_ids=batch["input_ids"].to(device),
                        attention_mask=batch["attention_mask"].to(device),
                    )
                    va_logits.append(out["logits"].float().cpu().numpy())
            logits_np = np.vstack(va_logits)
            exp_l = np.exp(logits_np - logits_np.max(axis=1, keepdims=True))
            probs = exp_l / exp_l.sum(axis=1, keepdims=True)
            rep = evaluate_predictions(y[va_idx], np.argmax(probs, axis=1), probs=probs)
            print(f"  Fold {fold} Epoch {ep + 1}: Val Balanced Acc = {rep.balanced_accuracy:.5f}")
            if rep.balanced_accuracy > best_ba:
                best_ba = rep.balanced_accuracy
                best_probs = probs
                torch.save(model.state_dict(), out_dir / f"fold{fold}_best.pt")

        oof_probs[va_idx] = best_probs

        if dl_te is not None and test_probs is not None:
            model.load_state_dict(torch.load(out_dir / f"fold{fold}_best.pt", map_location=device))
            model.eval()
            te_logits = []
            with torch.no_grad():
                for batch in dl_te:
                    out = model(
                        input_ids=batch["input_ids"].to(device),
                        attention_mask=batch["attention_mask"].to(device),
                    )
                    te_logits.append(out["logits"].float().cpu().numpy())
            t_np = np.vstack(te_logits)
            t_exp = np.exp(t_np - t_np.max(axis=1, keepdims=True))
            test_probs += (t_exp / t_exp.sum(axis=1, keepdims=True)) / float(len(splits))

    np.save(out_dir / "oof_probs.npy", oof_probs)
    if test_probs is not None:
        np.save(out_dir / "test_probs.npy", test_probs)
        print(f"Saved test probabilities -> {out_dir / 'test_probs.npy'}")
    final_rep = evaluate_predictions(y, np.argmax(oof_probs, axis=1), probs=oof_probs)
    print("\n=== FULL 5-FOLD OOF REPORT ===")
    print(final_rep.summary_str())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--test-csv", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--external-parquet", default=None)
    parser.add_argument("--truncate-layers", type=int, default=24)
    parser.add_argument("--load-in-4bit", action="store_true")
    args = parser.parse_args()
    train_two_stage(
        model_path=args.model_path,
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        output_dir=args.output_dir,
        external_parquet=args.external_parquet,
        truncate_layers=args.truncate_layers,
        load_in_4bit=args.load_in_4bit,
    )
