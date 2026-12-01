"""Multi-Backbone Two-Stage Causal LLM LoRA Classifier with Attention-Sink Masking.

Key Grandmaster innovations implemented here:
1. Truncated Transformer Trunk (e.g., 24/27/32 layers) for faster 2xT4 inference
   and richer mid-to-late stylistic hidden states.
2. Attention-Sink Masking (`mask[:, 0] = 0`): eliminates the 100x activation sink
   on token position 0 in causal LLMs that otherwise ruins unseen-prompt parity.
3. Multi-Depth Layer Fusion: learnable softmax weights over the last K layers,
   combining masked mean + masked std pooling into a discriminative authorship vector.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ntl_gm.constants import NUM_CLASSES

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - CPU-only local environments
    TORCH_AVAILABLE = False


@dataclass
class LoRABackboneConfig:
    model_name_or_path: str
    truncate_layers: Optional[int] = 24
    pool_last_k_layers: int = 8
    mask_attention_sink: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    num_classes: int = NUM_CLASSES
    head_dropout: float = 0.15


def masked_mean_std_pool(
    hidden_states: "torch.Tensor",
    attention_mask: "torch.Tensor",
    mask_attention_sink: bool = True,
) -> "torch.Tensor":
    """Pool [B, T, H] -> [B, 2*H] with optional token-0 attention-sink zeroing."""
    mask = attention_mask.clone().float()
    if mask_attention_sink and mask.size(1) > 1:
        # Zero out position 0 (BOS / attention sink) while guarding 1-token edge cases
        has_more_than_one = (mask.sum(dim=1, keepdim=True) > 1.5).float()
        mask[:, 0] = mask[:, 0] * (1.0 - has_more_than_one.squeeze(1))

    mask_exp = mask.unsqueeze(-1)  # [B, T, 1]
    denom = mask_exp.sum(dim=1).clamp(min=1e-6)  # [B, 1]

    mean = (hidden_states * mask_exp).sum(dim=1) / denom
    var = (((hidden_states - mean.unsqueeze(1)) ** 2) * mask_exp).sum(dim=1) / denom
    std = torch.sqrt(var.clamp(min=1e-6))
    return torch.cat([mean, std], dim=-1)


if TORCH_AVAILABLE:

    class CausalLLMAuthorshipClassifier(nn.Module):
        """Truncated Causal LLM + LoRA + Multi-Depth Attention-Sink-Masked Head."""

        def __init__(self, base_model: nn.Module, cfg: LoRABackboneConfig) -> None:
            super().__init__()
            self.cfg = cfg
            self.backbone = base_model
            self._maybe_truncate_layers(cfg.truncate_layers)

            hidden_size = int(self.backbone.config.hidden_size)
            self.layer_weights = nn.Parameter(torch.zeros(cfg.pool_last_k_layers))
            self.norm = nn.LayerNorm(hidden_size * 2)
            # Multi-Sample Dropout (5 parallel masks) for stronger generalization on 2,699 official rows
            self.dropouts = nn.ModuleList([nn.Dropout(cfg.head_dropout) for _ in range(5)])
            self.classifier = nn.Linear(hidden_size * 2, cfg.num_classes)

        def _maybe_truncate_layers(self, truncate_layers: Optional[int]) -> None:
            if truncate_layers is None:
                return
            # Supports Qwen2/Qwen3/Llama/Gemma HF CausalLM or base model structures
            core = getattr(self.backbone, "model", self.backbone)
            if hasattr(core, "layers") and len(core.layers) > truncate_layers:
                core.layers = core.layers[:truncate_layers]
                self.backbone.config.num_hidden_layers = truncate_layers

        def extract_embedding(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
        ) -> torch.Tensor:
            outputs = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )
            all_hidden = outputs.hidden_states
            k = min(self.cfg.pool_last_k_layers, len(all_hidden))
            selected = torch.stack(all_hidden[-k:], dim=0)  # [K, B, T, H]
            weights = F.softmax(self.layer_weights[:k], dim=0).view(k, 1, 1, 1)
            fused = (selected * weights).sum(dim=0)  # [B, T, H]
            pooled = masked_mean_std_pool(
                fused,
                attention_mask=attention_mask,
                mask_attention_sink=self.cfg.mask_attention_sink,
            )
            return self.norm(pooled)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            labels: Optional[torch.Tensor] = None,
            label_smoothing: float = 0.05,
        ) -> dict[str, torch.Tensor]:
            emb = self.extract_embedding(input_ids, attention_mask)
            logits = torch.stack([self.classifier(dp(emb)) for dp in self.dropouts], dim=0).mean(dim=0)
            out: dict[str, torch.Tensor] = {"logits": logits, "embedding": emb}
            if labels is not None:
                out["loss"] = F.cross_entropy(logits, labels, label_smoothing=label_smoothing)
            return out

        def trainable_state_dict(self) -> dict[str, torch.Tensor]:
            """Return ONLY trainable LoRA + head weights (~40MB instead of 14GB)."""
            return {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}
