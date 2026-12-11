"""
9 -> 3 层级多任务句对分类模型 (Hierarchical Multi-Task Classifier)：
核心创新组件：
1. 混合池化表示 (CLS + Attention Pooling)：相比单独使用 [CLS]，显式聚合长回答中的关键响应片段；
2. Multi-Sample Dropout (5 路并行 Dropout 平均)：降低小样本 (~3,448 条) 微调方差，提升泛化稳定性；
3. 粗细粒度双分类头：主头预测 3 类 clarity_label，辅助头预测 9 类 evasion_label；
4. 层级概率一致性正则 (Hierarchical KL Consistency Loss)：通过确定性映射矩阵 M (9x3) 将 9 类分布
   聚合为 3 类分布 p_{9->3} = p_9 @ M，对 p_3 与 p_{9->3} 施加双向 KL 一致性约束，实现粗细粒度双向纠偏。
"""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

from term_paper.data_hierarchical import get_rollup_matrix


class AttentionPooling(nn.Module):
    """可学习注意力池化层：对有效 token 加权聚合，突出回答中的关键立场地带。"""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        weights = self.attn(last_hidden_state).squeeze(-1)  # (B, L)
        weights = weights.masked_fill(attention_mask == 0, -1e4)
        probs = torch.softmax(weights, dim=-1).unsqueeze(-1)  # (B, L, 1)
        return torch.sum(last_hidden_state * probs, dim=1)    # (B, H)


class HierarchicalClarityModel(nn.Module):
    """支持 DeBERTa-v3 / RoBERTa 等任意预训练编码器的 9->3 层级多任务分类器。"""

    def __init__(
        self,
        model_name: str,
        num_coarse: int = 3,
        num_fine: int = 9,
        use_hierarchical: bool = True,
        lambda_fine: float = 0.45,
        lambda_kl: float = 0.25,
        label_smoothing: float = 0.05,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.model_name = model_name
        self.num_coarse = num_coarse
        self.num_fine = num_fine
        self.use_hierarchical = use_hierarchical
        self.lambda_fine = lambda_fine
        self.lambda_kl = lambda_kl
        self.label_smoothing = label_smoothing

        self.config = AutoConfig.from_pretrained(model_name)
        # 避免 DeBERTa-v3 在部分版本的 attention dropout 抖动
        if hasattr(self.config, "output_hidden_states"):
            self.config.output_hidden_states = False
        self.encoder = AutoModel.from_pretrained(model_name, config=self.config).float()
        if gradient_checkpointing and hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable()

        h_dim = self.config.hidden_size
        self.attn_pool = AttentionPooling(h_dim)
        self.layer_norm = nn.LayerNorm(h_dim * 2)
        self.dropouts = nn.ModuleList([nn.Dropout(p) for p in (0.1, 0.15, 0.2, 0.25, 0.3)])

        self.head_coarse = nn.Linear(h_dim * 2, num_coarse)
        self.head_fine = nn.Linear(h_dim * 2, num_fine) if use_hierarchical else None

        # 注册不可训练的 9->3 官方聚合矩阵 M
        self.register_buffer("rollup_mat", torch.tensor(get_rollup_matrix(), dtype=torch.float32))

    def _encode_pooled(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None and "roberta" not in self.model_name.lower():
            kwargs["token_type_ids"] = token_type_ids
        outputs = self.encoder(**kwargs)
        seq_out = outputs.last_hidden_state  # (B, L, H)
        cls_vec = seq_out[:, 0, :]
        attn_vec = self.attn_pool(seq_out, attention_mask)
        return self.layer_norm(torch.cat([cls_vec, attn_vec], dim=-1))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
        label_3: Optional[torch.Tensor] = None,
        label_9: Optional[torch.Tensor] = None,
        class_weights_3: Optional[torch.Tensor] = None,
        class_weights_9: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        pooled = self._encode_pooled(input_ids, attention_mask, token_type_ids)

        # Multi-Sample Dropout 显著提升小样本微调稳定性
        logits_3 = sum(self.head_coarse(dp(pooled)) for dp in self.dropouts) / len(self.dropouts)
        logits_9 = (
            sum(self.head_fine(dp(pooled)) for dp in self.dropouts) / len(self.dropouts)
            if self.use_hierarchical and self.head_fine is not None
            else None
        )

        res = {"logits_3": logits_3}
        if logits_9 is not None:
            res["logits_9"] = logits_9

        if label_3 is not None:
            loss_3 = F.cross_entropy(
                logits_3.float(),
                label_3,
                weight=class_weights_3.float() if class_weights_3 is not None else None,
                label_smoothing=self.label_smoothing,
            )
            total_loss = loss_3

            if self.use_hierarchical and logits_9 is not None and label_9 is not None:
                valid_mask = label_9 >= 0
                if valid_mask.any():
                    loss_9 = F.cross_entropy(
                        logits_9[valid_mask].float(),
                        label_9[valid_mask],
                        weight=class_weights_9.float() if class_weights_9 is not None else None,
                        label_smoothing=self.label_smoothing,
                    )
                    total_loss = total_loss + self.lambda_fine * loss_9

                # 层级概率双向 KL 一致性正则：对齐直接 3 类概率与 9->3 聚合概率
                p3 = torch.softmax(logits_3.float(), dim=-1).clamp(min=1e-6, max=1.0)
                p9 = torch.softmax(logits_9.float(), dim=-1)
                p9_to_3 = torch.matmul(p9, self.rollup_mat.float()).clamp(min=1e-6, max=1.0)
                kl_3_to_9 = F.kl_div(p3.log(), p9_to_3.detach(), reduction="batchmean")
                kl_9_to_3 = F.kl_div(p9_to_3.log(), p3.detach(), reduction="batchmean")
                loss_kl = 0.5 * (kl_3_to_9 + kl_9_to_3)
                total_loss = total_loss + self.lambda_kl * loss_kl

            res["loss"] = total_loss

        return res
