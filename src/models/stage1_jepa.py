from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import nn


SUPPORTED_ACTION_PF_POOLING = frozenset({"mean", "attention", "attention_max"})
ACTION_PF_LOCAL_ANCHOR_FLAG_INDEX = 21


def resolve_action_pf_pooling(pooling: str) -> str:
    normalized = pooling.strip().lower()
    if normalized not in SUPPORTED_ACTION_PF_POOLING:
        supported = ", ".join(sorted(SUPPORTED_ACTION_PF_POOLING))
        raise ValueError(f"config field 'action_pf_pooling' must be one of: {supported}")
    return normalized


@dataclass(frozen=True)
class Stage1JEPAConfig:
    in_channels: int = 3
    base_channels: int = 32
    latent_dim: int = 128
    predictor_hidden_dim: int = 256
    action_dim: int = 7
    use_actions: bool = False
    predict_actions: bool = False
    use_action_pf_tokens: bool = False
    action_pf_token_dim: int = 11
    action_pf_hidden_dim: int = 64
    action_pf_latent_dim: int = 32
    action_pf_pooling: str = "mean"
    use_action_pf_context: bool = False
    action_pf_context_temperature: float = 1.0
    action_pf_context_topk: int = 0
    action_pf_context_local_quota: int = 0
    action_pf_context_residual_scale_init: float = 1.0
    use_flow_head: bool = False
    flow_dim: int = 3
    flow_hidden_dim: int = 64
    use_pointcloud: bool = False
    point_dim: int = 3
    pointcloud_hidden_dim: int = 64
    pointcloud_fusion_weight: float = 0.1
    use_pointcloud_quality_gate: bool = False
    pointcloud_quality_floor: float = 0.0

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Stage1JEPAConfig":
        defaults = cls()

        def _get_int(name: str, default: int) -> int:
            value = payload.get(name, default)
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"config field '{name}' must be a positive integer")
            return value

        def _get_nonneg_float(name: str, default: float) -> float:
            value = payload.get(name, default)
            if not isinstance(value, (int, float)) or value < 0:
                raise ValueError(f"config field '{name}' must be a non-negative number")
            return float(value)

        def _get_pos_float(name: str, default: float) -> float:
            value = payload.get(name, default)
            if not isinstance(value, (int, float)) or value <= 0:
                raise ValueError(f"config field '{name}' must be a positive number")
            return float(value)

        def _get_nonneg_int(name: str, default: int) -> int:
            value = payload.get(name, default)
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"config field '{name}' must be a non-negative integer")
            return value

        use_actions = payload.get("use_actions", defaults.use_actions)
        if not isinstance(use_actions, bool):
            raise ValueError("config field 'use_actions' must be boolean")
        predict_actions = payload.get("predict_actions", defaults.predict_actions)
        if not isinstance(predict_actions, bool):
            raise ValueError("config field 'predict_actions' must be boolean")
        use_action_pf_tokens = payload.get("use_action_pf_tokens", defaults.use_action_pf_tokens)
        if not isinstance(use_action_pf_tokens, bool):
            raise ValueError("config field 'use_action_pf_tokens' must be boolean")
        action_pf_pooling = payload.get("action_pf_pooling", defaults.action_pf_pooling)
        if not isinstance(action_pf_pooling, str) or not action_pf_pooling.strip():
            raise ValueError("config field 'action_pf_pooling' must be a non-empty string")
        action_pf_pooling = resolve_action_pf_pooling(action_pf_pooling)
        use_action_pf_context = payload.get("use_action_pf_context", defaults.use_action_pf_context)
        if not isinstance(use_action_pf_context, bool):
            raise ValueError("config field 'use_action_pf_context' must be boolean")
        action_pf_context_temperature = _get_pos_float(
            "action_pf_context_temperature",
            defaults.action_pf_context_temperature,
        )
        action_pf_context_topk = _get_nonneg_int(
            "action_pf_context_topk",
            defaults.action_pf_context_topk,
        )
        action_pf_context_local_quota = _get_nonneg_int(
            "action_pf_context_local_quota",
            defaults.action_pf_context_local_quota,
        )
        action_pf_context_residual_scale_init = _get_pos_float(
            "action_pf_context_residual_scale_init",
            defaults.action_pf_context_residual_scale_init,
        )
        if action_pf_context_local_quota > 0 and action_pf_context_topk <= 0:
            raise ValueError("config field 'action_pf_context_local_quota' requires positive 'action_pf_context_topk'")
        if action_pf_context_local_quota > action_pf_context_topk:
            raise ValueError("config field 'action_pf_context_local_quota' must be <= 'action_pf_context_topk'")
        use_flow_head = payload.get("use_flow_head", defaults.use_flow_head)
        if not isinstance(use_flow_head, bool):
            raise ValueError("config field 'use_flow_head' must be boolean")
        use_pointcloud = payload.get("use_pointcloud", defaults.use_pointcloud)
        if not isinstance(use_pointcloud, bool):
            raise ValueError("config field 'use_pointcloud' must be boolean")
        use_pointcloud_quality_gate = payload.get("use_pointcloud_quality_gate", defaults.use_pointcloud_quality_gate)
        if not isinstance(use_pointcloud_quality_gate, bool):
            raise ValueError("config field 'use_pointcloud_quality_gate' must be boolean")
        pointcloud_quality_floor = _get_nonneg_float("pointcloud_quality_floor", defaults.pointcloud_quality_floor)
        if pointcloud_quality_floor > 1.0:
            raise ValueError("config field 'pointcloud_quality_floor' must be within [0, 1]")

        return cls(
            in_channels=_get_int("in_channels", defaults.in_channels),
            base_channels=_get_int("base_channels", defaults.base_channels),
            latent_dim=_get_int("latent_dim", defaults.latent_dim),
            predictor_hidden_dim=_get_int("predictor_hidden_dim", defaults.predictor_hidden_dim),
            action_dim=_get_int("action_dim", defaults.action_dim),
            use_actions=use_actions,
            predict_actions=predict_actions,
            use_action_pf_tokens=use_action_pf_tokens,
            action_pf_token_dim=_get_int("action_pf_token_dim", defaults.action_pf_token_dim),
            action_pf_hidden_dim=_get_int("action_pf_hidden_dim", defaults.action_pf_hidden_dim),
            action_pf_latent_dim=_get_int("action_pf_latent_dim", defaults.action_pf_latent_dim),
            action_pf_pooling=action_pf_pooling,
            use_action_pf_context=use_action_pf_context,
            action_pf_context_temperature=action_pf_context_temperature,
            action_pf_context_topk=action_pf_context_topk,
            action_pf_context_local_quota=action_pf_context_local_quota,
            action_pf_context_residual_scale_init=action_pf_context_residual_scale_init,
            use_flow_head=use_flow_head,
            flow_dim=_get_int("flow_dim", defaults.flow_dim),
            flow_hidden_dim=_get_int("flow_hidden_dim", defaults.flow_hidden_dim),
            use_pointcloud=use_pointcloud,
            point_dim=_get_int("point_dim", defaults.point_dim),
            pointcloud_hidden_dim=_get_int("pointcloud_hidden_dim", defaults.pointcloud_hidden_dim),
            pointcloud_fusion_weight=_get_nonneg_float("pointcloud_fusion_weight", defaults.pointcloud_fusion_weight),
            use_pointcloud_quality_gate=use_pointcloud_quality_gate,
            pointcloud_quality_floor=pointcloud_quality_floor,
        )


class PointCloudEncoder(nn.Module):
    def __init__(
        self,
        point_dim: int,
        hidden_dim: int,
        output_dim: int,
    ) -> None:
        super().__init__()
        self.point_dim = point_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.per_point_mlp = nn.Sequential(
            nn.Linear(point_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.output = nn.Linear(hidden_dim, output_dim)

    def forward(
        self,
        pointcloud: torch.Tensor,
        pointcloud_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if pointcloud.ndim != 4:
            raise ValueError(f"pointcloud must have shape [B, T, N, D], got {tuple(pointcloud.shape)}")
        batch_size, time_steps, _, point_dim = pointcloud.shape
        if point_dim != self.point_dim:
            raise ValueError(f"pointcloud last dimension must be {self.point_dim}, got {point_dim}")

        flat_points = pointcloud.reshape(batch_size * time_steps, -1, point_dim)
        finite_mask = torch.isfinite(flat_points).all(dim=-1)
        flat_points = torch.nan_to_num(flat_points, nan=0.0, posinf=0.0, neginf=0.0)

        point_features = self.per_point_mlp(flat_points)
        point_features = point_features * finite_mask.unsqueeze(-1).to(point_features.dtype)
        valid_counts = finite_mask.sum(dim=1, keepdim=True).clamp_min(1).to(point_features.dtype)
        pooled = point_features.sum(dim=1) / valid_counts
        encoded = self.output(pooled).reshape(batch_size, time_steps, self.output_dim)

        if pointcloud_mask is None:
            return encoded
        if pointcloud_mask.shape != (batch_size, time_steps):
            raise ValueError(
                f"pointcloud_mask must have shape {(batch_size, time_steps)}, got {tuple(pointcloud_mask.shape)}"
            )
        return encoded * pointcloud_mask.unsqueeze(-1).to(encoded.dtype)


class ActionPFEncoder(nn.Module):
    def __init__(
        self,
        token_dim: int,
        hidden_dim: int,
        output_dim: int,
        pooling: str = "mean",
    ) -> None:
        super().__init__()
        self.token_dim = token_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.pooling = resolve_action_pf_pooling(pooling)
        self.per_token_mlp = nn.Sequential(
            nn.Linear(token_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        pooled_dim = hidden_dim
        self.attention_score: nn.Linear | None = None
        if self.pooling in {"attention", "attention_max"}:
            self.attention_score = nn.Linear(hidden_dim, 1)
        if self.pooling == "attention_max":
            pooled_dim = hidden_dim * 2
        self.output = nn.Linear(pooled_dim, output_dim)

    def encode_structured(
        self,
        action_pf_token: torch.Tensor,
        action_pf_token_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if action_pf_token.ndim != 4:
            raise ValueError(
                f"action_pf_token must have shape [B, T, K, D], got {tuple(action_pf_token.shape)}"
            )
        batch_size, time_steps, token_count, token_dim = action_pf_token.shape
        if token_dim != self.token_dim:
            raise ValueError(f"action_pf_token last dimension must be {self.token_dim}, got {token_dim}")

        flat_tokens = action_pf_token.reshape(batch_size * time_steps, token_count, token_dim)
        finite_mask = torch.isfinite(flat_tokens).all(dim=-1)
        nonzero_mask = torch.any(flat_tokens.abs() > 0, dim=-1)
        token_valid = finite_mask & nonzero_mask
        if action_pf_token_mask is not None:
            if action_pf_token_mask.shape != (batch_size, time_steps):
                raise ValueError(
                    "action_pf_token_mask must have shape "
                    f"{(batch_size, time_steps)}, got {tuple(action_pf_token_mask.shape)}"
                )
            token_valid = token_valid & action_pf_token_mask.reshape(batch_size * time_steps, 1)

        flat_tokens = torch.nan_to_num(flat_tokens, nan=0.0, posinf=0.0, neginf=0.0)
        token_features = self.per_token_mlp(flat_tokens)
        token_features = token_features * token_valid.unsqueeze(-1).to(token_features.dtype)

        attention_weights: torch.Tensor | None = None
        if self.pooling == "mean":
            valid_counts = token_valid.sum(dim=1, keepdim=True).clamp_min(1).to(token_features.dtype)
            pooled = token_features.sum(dim=1) / valid_counts
        else:
            assert self.attention_score is not None
            scores = self.attention_score(token_features).squeeze(-1)
            scores = scores.masked_fill(~token_valid, torch.finfo(scores.dtype).min)
            raw_attention = torch.softmax(scores, dim=1)
            raw_attention = raw_attention * token_valid.to(raw_attention.dtype)
            attention_denominator = raw_attention.sum(dim=1, keepdim=True).clamp_min(1e-6)
            has_valid = token_valid.any(dim=1, keepdim=True)
            attention_weights = torch.where(
                has_valid,
                raw_attention / attention_denominator,
                torch.zeros_like(raw_attention),
            )
            pooled_attention = (token_features * attention_weights.unsqueeze(-1)).sum(dim=1)
            if self.pooling == "attention_max":
                masked_features = token_features.masked_fill(~token_valid.unsqueeze(-1), torch.finfo(token_features.dtype).min)
                pooled_max = masked_features.amax(dim=1)
                pooled_max = torch.where(
                    has_valid.expand_as(pooled_max),
                    pooled_max,
                    torch.zeros_like(pooled_max),
                )
                pooled = torch.cat([pooled_attention, pooled_max], dim=-1)
            else:
                pooled = pooled_attention

        step_valid = token_valid.any(dim=1, keepdim=True)
        encoded = self.output(pooled) * step_valid.to(pooled.dtype)
        encoded = encoded.reshape(batch_size, time_steps, self.output_dim)
        return {
            "encoded": encoded,
            "token_features": token_features.reshape(batch_size, time_steps, token_count, self.hidden_dim),
            "token_valid_mask": token_valid.reshape(batch_size, time_steps, token_count),
            "attention_weights": (
                attention_weights.reshape(batch_size, time_steps, token_count)
                if attention_weights is not None
                else None
            ),
        }

    def forward(
        self,
        action_pf_token: torch.Tensor,
        action_pf_token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        encoded = self.encode_structured(
            action_pf_token=action_pf_token,
            action_pf_token_mask=action_pf_token_mask,
        )["encoded"]
        if action_pf_token_mask is None:
            return encoded
        return encoded * action_pf_token_mask.unsqueeze(-1).to(encoded.dtype)


class ActionPFContextFusion(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        token_hidden_dim: int,
        action_latent_dim: int,
        temperature: float = 1.0,
        topk: int = 0,
        local_quota: int = 0,
        residual_scale_init: float = 1.0,
    ) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError(f"temperature must be positive, got {temperature}")
        if topk < 0:
            raise ValueError(f"topk must be non-negative, got {topk}")
        if local_quota < 0:
            raise ValueError(f"local_quota must be non-negative, got {local_quota}")
        if local_quota > 0 and topk <= 0:
            raise ValueError("local_quota requires positive topk")
        if local_quota > topk:
            raise ValueError(f"local_quota must be <= topk, got local_quota={local_quota}, topk={topk}")
        if residual_scale_init <= 0:
            raise ValueError(f"residual_scale_init must be positive, got {residual_scale_init}")
        self.latent_dim = latent_dim
        self.token_hidden_dim = token_hidden_dim
        self.action_latent_dim = action_latent_dim
        self.temperature = float(temperature)
        self.topk = int(topk)
        self.local_quota = int(local_quota)
        fusion_hidden_dim = max(token_hidden_dim, action_latent_dim)
        self.query = nn.Linear(latent_dim, token_hidden_dim)
        self.key = nn.Linear(token_hidden_dim, token_hidden_dim)
        self.value = nn.Linear(token_hidden_dim, action_latent_dim)
        self.log_residual_scale = nn.Parameter(torch.full((action_latent_dim,), math.log(residual_scale_init)))
        self.gate = nn.Sequential(
            nn.Linear(latent_dim + action_latent_dim * 2, fusion_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(fusion_hidden_dim, action_latent_dim),
            nn.Sigmoid(),
        )

    @staticmethod
    def _select_topk_mask(
        scores: torch.Tensor,
        valid_mask: torch.Tensor,
        k: int,
    ) -> torch.Tensor:
        if k <= 0:
            return torch.zeros_like(valid_mask)
        token_count = valid_mask.shape[-1]
        k = min(k, token_count)
        masked_scores = scores.masked_fill(~valid_mask, torch.finfo(scores.dtype).min)
        indices = masked_scores.topk(k=k, dim=-1).indices
        selected_mask = torch.zeros_like(valid_mask)
        selected_mask.scatter_(dim=-1, index=indices, value=True)
        return selected_mask & valid_mask

    def forward(
        self,
        current_latents: torch.Tensor,
        action_pf_latents: torch.Tensor,
        token_features: torch.Tensor,
        token_valid_mask: torch.Tensor | None = None,
        local_anchor_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if current_latents.ndim != 3:
            raise ValueError(f"current_latents must have shape [B, T, D], got {tuple(current_latents.shape)}")
        if action_pf_latents.ndim != 3:
            raise ValueError(f"action_pf_latents must have shape [B, T, D], got {tuple(action_pf_latents.shape)}")
        if token_features.ndim != 4:
            raise ValueError(f"token_features must have shape [B, T, K, H], got {tuple(token_features.shape)}")
        batch_size, transition_steps, latent_dim = current_latents.shape
        action_batch, action_steps, action_latent_dim = action_pf_latents.shape
        token_batch, token_steps, token_count, token_hidden_dim = token_features.shape
        if action_batch != batch_size or token_batch != batch_size:
            raise ValueError("current_latents, action_pf_latents, and token_features must share the same batch size")
        if action_steps != transition_steps or token_steps != transition_steps:
            raise ValueError(
                "current_latents, action_pf_latents, and token_features must share the same time dimension: "
                f"current_latents={tuple(current_latents.shape)}, "
                f"action_pf_latents={tuple(action_pf_latents.shape)}, token_features={tuple(token_features.shape)}"
            )
        if latent_dim != self.latent_dim:
            raise ValueError(f"current_latents latent dim must be {self.latent_dim}, got {latent_dim}")
        if action_latent_dim != self.action_latent_dim:
            raise ValueError(f"action_pf_latents last dim must be {self.action_latent_dim}, got {action_latent_dim}")
        if token_hidden_dim != self.token_hidden_dim:
            raise ValueError(f"token_features last dim must be {self.token_hidden_dim}, got {token_hidden_dim}")
        if token_valid_mask is not None and token_valid_mask.shape != (batch_size, transition_steps, token_count):
            raise ValueError(
                "token_valid_mask must have shape "
                f"{(batch_size, transition_steps, token_count)}, got {tuple(token_valid_mask.shape)}"
            )
        if local_anchor_mask is not None and local_anchor_mask.shape != (batch_size, transition_steps, token_count):
            raise ValueError(
                "local_anchor_mask must have shape "
                f"{(batch_size, transition_steps, token_count)}, got {tuple(local_anchor_mask.shape)}"
            )

        if token_valid_mask is None:
            token_valid_mask = torch.ones(
                (batch_size, transition_steps, token_count),
                dtype=torch.bool,
                device=token_features.device,
            )
        if local_anchor_mask is not None:
            local_anchor_mask = local_anchor_mask & token_valid_mask

        query = self.query(current_latents)
        key = self.key(token_features)
        value = self.value(token_features)
        scores = (query.unsqueeze(2) * key).sum(dim=-1) / math.sqrt(float(self.token_hidden_dim))
        scaled_scores = scores / self.temperature

        if 0 < self.topk < token_count:
            selected_mask = self._select_topk_mask(scaled_scores, token_valid_mask, self.topk)
            if self.local_quota > 0 and local_anchor_mask is not None:
                local_mask = token_valid_mask & local_anchor_mask
                nonlocal_mask = token_valid_mask & ~local_anchor_mask
                local_quota_mask = self._select_topk_mask(scaled_scores, local_mask, self.local_quota)
                nonlocal_quota = self.topk - self.local_quota
                nonlocal_quota_mask = self._select_topk_mask(scaled_scores, nonlocal_mask, nonlocal_quota)
                enough_local = local_mask.sum(dim=-1) >= self.local_quota
                enough_nonlocal = nonlocal_mask.sum(dim=-1) >= nonlocal_quota
                can_balance = enough_local & enough_nonlocal
                balanced_mask = local_quota_mask | nonlocal_quota_mask
                selected_mask = torch.where(can_balance.unsqueeze(-1), balanced_mask, selected_mask)
        else:
            selected_mask = token_valid_mask

        has_selected = selected_mask.any(dim=-1, keepdim=True)
        sparse_scores = scaled_scores.masked_fill(~selected_mask, torch.finfo(scaled_scores.dtype).min)
        sparse_scores = torch.where(
            has_selected,
            sparse_scores,
            torch.zeros_like(sparse_scores),
        )
        raw_attention = torch.softmax(sparse_scores, dim=-1)
        raw_attention = raw_attention * selected_mask.to(raw_attention.dtype)
        attention_denominator = raw_attention.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        attention_weights = torch.where(
            has_selected,
            raw_attention / attention_denominator,
            torch.zeros_like(raw_attention),
        )
        context_latents = (value * attention_weights.unsqueeze(-1)).sum(dim=2)
        context_latents = torch.where(
            has_selected.expand_as(context_latents),
            context_latents,
            torch.zeros_like(context_latents),
        )
        context_gate = self.gate(torch.cat([current_latents, action_pf_latents, context_latents], dim=-1))
        context_gate = context_gate * has_selected.to(context_gate.dtype)
        residual_scale = torch.exp(self.log_residual_scale).reshape(1, 1, self.action_latent_dim)
        context_residual = residual_scale * context_gate * context_latents
        conditioned_action_pf_latents = action_pf_latents + context_residual
        return {
            "conditioned_action_pf_latents": conditioned_action_pf_latents,
            "context_latents": context_latents,
            "attention_weights": attention_weights,
            "context_gate": context_gate,
            "selected_mask": selected_mask,
            "residual_scale": residual_scale.reshape(self.action_latent_dim),
            "context_residual": context_residual,
        }


class SparseFlowHead(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        token_hidden_dim: int,
        hidden_dim: int,
        flow_dim: int,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.token_hidden_dim = token_hidden_dim
        self.hidden_dim = hidden_dim
        self.flow_dim = flow_dim
        self.net = nn.Sequential(
            nn.Linear(latent_dim + token_hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, flow_dim),
        )

    def forward(
        self,
        predicted_next: torch.Tensor,
        token_features: torch.Tensor,
        token_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if predicted_next.ndim != 3:
            raise ValueError(f"predicted_next must have shape [B, T-1, D], got {tuple(predicted_next.shape)}")
        if token_features.ndim != 4:
            raise ValueError(f"token_features must have shape [B, T, K, H], got {tuple(token_features.shape)}")
        batch_size, transition_steps, latent_dim = predicted_next.shape
        token_batch, time_steps, token_count, token_hidden_dim = token_features.shape
        if token_batch != batch_size or time_steps != transition_steps + 1:
            raise ValueError(
                "token_features time dimension must be one step longer than predicted_next: "
                f"predicted_next={tuple(predicted_next.shape)}, token_features={tuple(token_features.shape)}"
            )
        if latent_dim != self.latent_dim:
            raise ValueError(f"predicted_next latent dim must be {self.latent_dim}, got {latent_dim}")
        if token_hidden_dim != self.token_hidden_dim:
            raise ValueError(f"token_features hidden dim must be {self.token_hidden_dim}, got {token_hidden_dim}")

        transition_tokens = token_features[:, :-1]
        repeated_latent = predicted_next.unsqueeze(2).expand(batch_size, transition_steps, token_count, latent_dim)
        predicted_flow = self.net(torch.cat([repeated_latent, transition_tokens], dim=-1))
        if token_valid_mask is not None:
            if token_valid_mask.shape != (batch_size, time_steps, token_count):
                raise ValueError(
                    "token_valid_mask must have shape "
                    f"{(batch_size, time_steps, token_count)}, got {tuple(token_valid_mask.shape)}"
                )
            predicted_flow = predicted_flow * token_valid_mask[:, :-1].unsqueeze(-1).to(predicted_flow.dtype)
        return predicted_flow


class Stage1JEPA(nn.Module):
    def __init__(self, config: Stage1JEPAConfig | None = None) -> None:
        super().__init__()
        self.config = config or Stage1JEPAConfig()
        if self.config.use_actions and self.config.use_action_pf_tokens:
            raise ValueError("use_actions and use_action_pf_tokens cannot both be enabled")
        if self.config.use_action_pf_context and not self.config.use_action_pf_tokens:
            raise ValueError("use_action_pf_context requires use_action_pf_tokens=True")
        if self.config.use_flow_head and not self.config.use_action_pf_tokens:
            raise ValueError("use_flow_head requires use_action_pf_tokens=True")

        c = self.config.base_channels
        self.encoder = nn.Sequential(
            nn.Conv2d(self.config.in_channels, c, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, c * 2, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c * 2, c * 4, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(c * 4, self.config.latent_dim),
        )
        self.pointcloud_encoder: PointCloudEncoder | None = None
        if self.config.use_pointcloud:
            self.pointcloud_encoder = PointCloudEncoder(
                point_dim=self.config.point_dim,
                hidden_dim=self.config.pointcloud_hidden_dim,
                output_dim=self.config.latent_dim,
            )
        self.action_pf_encoder: ActionPFEncoder | None = None
        if self.config.use_action_pf_tokens:
            self.action_pf_encoder = ActionPFEncoder(
                token_dim=self.config.action_pf_token_dim,
                hidden_dim=self.config.action_pf_hidden_dim,
                output_dim=self.config.action_pf_latent_dim,
                pooling=self.config.action_pf_pooling,
            )
        self.action_pf_context_fusion: ActionPFContextFusion | None = None
        if self.config.use_action_pf_context:
            self.action_pf_context_fusion = ActionPFContextFusion(
                latent_dim=self.config.latent_dim,
                token_hidden_dim=self.config.action_pf_hidden_dim,
                action_latent_dim=self.config.action_pf_latent_dim,
                temperature=self.config.action_pf_context_temperature,
                topk=self.config.action_pf_context_topk,
                local_quota=self.config.action_pf_context_local_quota,
                residual_scale_init=self.config.action_pf_context_residual_scale_init,
            )
        self.flow_head: SparseFlowHead | None = None
        if self.config.use_flow_head:
            self.flow_head = SparseFlowHead(
                latent_dim=self.config.latent_dim,
                token_hidden_dim=self.config.action_pf_hidden_dim,
                hidden_dim=self.config.flow_hidden_dim,
                flow_dim=self.config.flow_dim,
            )

        predictor_input_dim = self.config.latent_dim
        if self.config.use_actions:
            predictor_input_dim += self.config.action_dim
        elif self.config.use_action_pf_tokens:
            predictor_input_dim += self.config.action_pf_latent_dim
        self.predictor = nn.Sequential(
            nn.Linear(predictor_input_dim, self.config.predictor_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.config.predictor_hidden_dim, self.config.latent_dim),
        )
        self.action_head: nn.Module | None = None
        if self.config.predict_actions:
            self.action_head = nn.Sequential(
                nn.Linear(self.config.latent_dim * 2, self.config.predictor_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(self.config.predictor_hidden_dim, self.config.action_dim),
            )

    def encode_frames(self, frames: torch.Tensor) -> torch.Tensor:
        if frames.ndim != 5:
            raise ValueError(f"frames must have shape [B, T, C, H, W], got {tuple(frames.shape)}")
        batch_size, time_steps, channels, height, width = frames.shape
        encoded = self.encoder(frames.reshape(batch_size * time_steps, channels, height, width))
        return encoded.reshape(batch_size, time_steps, self.config.latent_dim)

    def encode_pointcloud(
        self,
        pointcloud: torch.Tensor,
        pointcloud_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.pointcloud_encoder is None:
            raise ValueError("pointcloud encoder is not initialized when use_pointcloud=False")
        return self.pointcloud_encoder(pointcloud=pointcloud, pointcloud_mask=pointcloud_mask)

    def encode_action_pf(
        self,
        action_pf_token: torch.Tensor,
        action_pf_token_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.action_pf_encoder is None:
            raise ValueError("action PF encoder is not initialized when use_action_pf_tokens=False")
        return self.action_pf_encoder(
            action_pf_token=action_pf_token,
            action_pf_token_mask=action_pf_token_mask,
        )

    def forward(
        self,
        frames: torch.Tensor,
        action_canonical: torch.Tensor | None = None,
        action_pf_token: torch.Tensor | None = None,
        action_pf_token_mask: torch.Tensor | None = None,
        pcd: torch.Tensor | None = None,
        pcd_mask: torch.Tensor | None = None,
        pcd_quality: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        latents = self.encode_frames(frames)
        pointcloud_latents: torch.Tensor | None = None
        pointcloud_gate: torch.Tensor | None = None
        action_pf_latents: torch.Tensor | None = None
        action_pf_encoding: dict[str, torch.Tensor] | None = None
        action_pf_context: dict[str, torch.Tensor] | None = None
        if self.config.use_pointcloud:
            if pcd is None:
                raise ValueError("pcd is required when use_pointcloud=True")
            if pcd_mask is None:
                raise ValueError("pcd_mask is required when use_pointcloud=True")
            pointcloud_latents = self.encode_pointcloud(pointcloud=pcd, pointcloud_mask=pcd_mask)
            if self.config.use_pointcloud_quality_gate:
                if pcd_quality is None:
                    raise ValueError("pcd_quality is required when use_pointcloud_quality_gate=True")
                if pcd_quality.shape != pcd_mask.shape:
                    raise ValueError(
                        f"pcd_quality must have shape {tuple(pcd_mask.shape)}, got {tuple(pcd_quality.shape)}"
                    )
                pointcloud_gate = self.config.pointcloud_quality_floor + (
                    1.0 - self.config.pointcloud_quality_floor
                ) * torch.clamp(pcd_quality, min=0.0, max=1.0)
                pointcloud_gate = pointcloud_gate * pcd_mask.to(pointcloud_gate.dtype)
                pointcloud_latents = pointcloud_latents * pointcloud_gate.unsqueeze(-1)
            latents = latents + self.config.pointcloud_fusion_weight * pointcloud_latents
        current_latents = latents[:, :-1]
        target_latents = latents[:, 1:]

        if self.config.use_actions:
            if action_canonical is None:
                raise ValueError("action_canonical is required when use_actions=True")
            predictor_input = torch.cat([current_latents, action_canonical[:, :-1]], dim=-1)
        elif self.config.use_action_pf_tokens or self.config.use_flow_head:
            if action_pf_token is None:
                raise ValueError("action_pf_token is required when use_action_pf_tokens=True")
            if action_pf_token_mask is None:
                raise ValueError("action_pf_token_mask is required when use_action_pf_tokens=True")
            if self.action_pf_encoder is None:
                raise ValueError("action PF encoder is not initialized when use_action_pf_tokens=False")
            action_pf_encoding = self.action_pf_encoder.encode_structured(
                action_pf_token=action_pf_token,
                action_pf_token_mask=action_pf_token_mask,
            )
            action_pf_latents = action_pf_encoding["encoded"]
            predictor_action_pf_latents = action_pf_latents[:, :-1]
            if self.action_pf_context_fusion is not None:
                local_anchor_mask: torch.Tensor | None = None
                if (
                    self.config.action_pf_context_local_quota > 0
                    and action_pf_token.shape[-1] > ACTION_PF_LOCAL_ANCHOR_FLAG_INDEX
                ):
                    local_anchor_mask = action_pf_token[:, :-1, :, ACTION_PF_LOCAL_ANCHOR_FLAG_INDEX] > 0.5
                action_pf_context = self.action_pf_context_fusion(
                    current_latents=current_latents,
                    action_pf_latents=predictor_action_pf_latents,
                    token_features=action_pf_encoding["token_features"][:, :-1],
                    token_valid_mask=action_pf_encoding["token_valid_mask"][:, :-1],
                    local_anchor_mask=local_anchor_mask,
                )
                predictor_action_pf_latents = action_pf_context["conditioned_action_pf_latents"]
            predictor_input = torch.cat([current_latents, predictor_action_pf_latents], dim=-1)
        else:
            predictor_input = current_latents

        predicted_next = self.predictor(predictor_input)
        outputs = {
            "latents": latents,
            "pred_next": predicted_next,
            "target_next": target_latents.detach(),
        }
        if pointcloud_latents is not None:
            outputs["pointcloud_latents"] = pointcloud_latents
        if pointcloud_gate is not None:
            outputs["pointcloud_gate"] = pointcloud_gate
        if action_pf_latents is not None:
            outputs["action_pf_latents"] = action_pf_latents
        if action_pf_encoding is not None and action_pf_encoding.get("attention_weights") is not None:
            outputs["action_pf_attention"] = action_pf_encoding["attention_weights"]
        if action_pf_context is not None:
            outputs["action_pf_conditioned_latents"] = action_pf_context["conditioned_action_pf_latents"]
            outputs["action_pf_context"] = action_pf_context["context_latents"]
            outputs["action_pf_context_attention"] = action_pf_context["attention_weights"]
            outputs["action_pf_context_gate"] = action_pf_context["context_gate"]
            outputs["action_pf_context_selected_mask"] = action_pf_context["selected_mask"]
            outputs["action_pf_context_residual_scale"] = action_pf_context["residual_scale"]
            outputs["action_pf_context_residual"] = action_pf_context["context_residual"]
        if self.flow_head is not None:
            if action_pf_encoding is None:
                raise ValueError("flow head requires action PF token features")
            outputs["pred_flow"] = self.flow_head(
                predicted_next=predicted_next,
                token_features=action_pf_encoding["token_features"],
                token_valid_mask=action_pf_encoding["token_valid_mask"],
            )
        if self.action_head is not None:
            outputs["pred_action"] = self.action_head(torch.cat([current_latents, predicted_next], dim=-1))
        return outputs


def _masked_transition_mean(per_transition: torch.Tensor, quality_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    if quality_mask is not None:
        transition_mask = quality_mask[:, :-1] & quality_mask[:, 1:]
        if torch.any(transition_mask):
            return per_transition[transition_mask].mean(), transition_mask
    transition_mask = torch.ones_like(per_transition, dtype=torch.bool)
    return per_transition.mean(), transition_mask


def compute_stage1_jepa_loss(
    outputs: dict[str, torch.Tensor],
    action_canonical: torch.Tensor | None = None,
    quality_mask: torch.Tensor | None = None,
    action_loss_weight: float = 0.0,
    flow_target: torch.Tensor | None = None,
    flow_mask: torch.Tensor | None = None,
    flow_loss_weight: float = 0.0,
) -> dict[str, torch.Tensor]:
    if action_loss_weight < 0:
        raise ValueError("action_loss_weight must be non-negative")
    if flow_loss_weight < 0:
        raise ValueError("flow_loss_weight must be non-negative")

    pred_next = outputs["pred_next"]
    target_next = outputs["target_next"]
    per_transition = torch.mean((pred_next - target_next) ** 2, dim=-1)
    loss_jepa, transition_mask = _masked_transition_mean(per_transition, quality_mask=quality_mask)

    loss_act = torch.zeros((), device=pred_next.device, dtype=pred_next.dtype)
    if action_loss_weight > 0:
        if action_canonical is None:
            raise ValueError("action_canonical is required when action_loss_weight > 0")
        pred_action = outputs.get("pred_action")
        if pred_action is None:
            raise ValueError("model outputs must include 'pred_action' when action_loss_weight > 0")
        target_action = action_canonical[:, :-1]
        per_transition_action = torch.mean((pred_action - target_action) ** 2, dim=-1)
        loss_act, _ = _masked_transition_mean(per_transition_action, quality_mask=quality_mask)

    loss_flow = torch.zeros((), device=pred_next.device, dtype=pred_next.dtype)
    valid_flow_token_rate = torch.zeros((), device=pred_next.device, dtype=pred_next.dtype)
    if flow_loss_weight > 0:
        pred_flow = outputs.get("pred_flow")
        if pred_flow is None:
            raise ValueError("model outputs must include 'pred_flow' when flow_loss_weight > 0")
        if flow_target is None:
            raise ValueError("flow_target is required when flow_loss_weight > 0")
        if pred_flow.shape != flow_target.shape:
            raise ValueError(f"flow_target must have shape {tuple(pred_flow.shape)}, got {tuple(flow_target.shape)}")
        per_flow_token = torch.mean((pred_flow - flow_target) ** 2, dim=-1)
        effective_flow_mask = torch.ones_like(per_flow_token, dtype=torch.bool)
        if flow_mask is not None:
            if flow_mask.shape != per_flow_token.shape:
                raise ValueError(
                    f"flow_mask must have shape {tuple(per_flow_token.shape)}, got {tuple(flow_mask.shape)}"
                )
            effective_flow_mask = effective_flow_mask & flow_mask
        if quality_mask is not None:
            effective_flow_mask = effective_flow_mask & (quality_mask[:, :-1] & quality_mask[:, 1:]).unsqueeze(-1)
        if torch.any(effective_flow_mask):
            loss_flow = per_flow_token[effective_flow_mask].mean()
            valid_flow_token_rate = effective_flow_mask.float().mean()

    total_loss = loss_jepa + action_loss_weight * loss_act + flow_loss_weight * loss_flow

    return {
        "loss_jepa": loss_jepa,
        "loss_act": loss_act,
        "loss_flow": loss_flow,
        "total_loss": total_loss,
        "valid_transition_rate": transition_mask.float().mean(),
        "valid_flow_token_rate": valid_flow_token_rate,
    }
