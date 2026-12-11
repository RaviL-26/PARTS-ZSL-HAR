from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.common.imu_encoders import build_imu_encoder
from models.registry import MODEL_REGISTRY
from utils.channel import parse_channel_name
from utils.body_part_grounding import (
    PartGrounding,
    build_grounded_physical_graph,
    coerce_part_groundings,
    grounding_by_part,
)
from .components import Projector, TextEncoder


_DESC_RE = re.compile(
    r"^IMU on (.*?): "
    r"(dominant|secondary|idle) "
    r"(periodic|impulsive|sustained|transitional) motion with "
    r"(vertical|forward-back|lateral|rotation|multi-axis) axis, "
    r"(low|mid|high) frequency, "
    r"(small|medium|large) amplitude, "
    r"(regular|irregular) regularity\."
    r"$"
)


                                                                            
                                                                                
                                                                           
                                 
PART_ATTR_VOCAB: Dict[str, List[str]] = {
    "dominance": ["dominant", "secondary", "idle"],
    "motion_type": ["periodic", "impulsive", "sustained", "transitional"],
    "axis": ["vertical", "forward-back", "lateral", "rotation", "multi-axis"],
    "frequency": ["low", "mid", "high"],
    "amplitude": ["small", "medium", "large"],
    "regularity": ["regular", "irregular"],
}


def _norm_name(x: str) -> str:
    return x.replace(".", " ").strip().lower()


class BodyPartPooling(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.score = nn.Linear(d_model, 1)

    def forward(self, h: torch.Tensor, part_ids: torch.Tensor, num_parts: int) -> torch.Tensor:
                    
        part_feats = []
        for p in range(num_parts):
            idx = torch.nonzero(part_ids == p, as_tuple=False).flatten()
            if idx.numel() == 0:
                part_feats.append(h.new_zeros(h.size(0), h.size(-1)))
                continue
            hp = h[:, idx, :]
            w = torch.softmax(self.score(hp).squeeze(-1), dim=-1)
            part_feats.append((hp * w.unsqueeze(-1)).sum(dim=1))
        return torch.stack(part_feats, dim=1)           


class AttentionPooling(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.score = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
                        
        w = torch.softmax(self.score(x).squeeze(-1), dim=-1)
        return (x * w.unsqueeze(-1)).sum(dim=-2)


class PartAttributeHeads(nn.Module):
    """Part-level semantic attribute predictors.

    Each head predicts one closed-vocabulary IMU semantic attribute for every
    body part.  This replaces the old attr branch that used a 10-way seen-action
    CE target and therefore could not form a true ZSL semantic bridge.
    """

    def __init__(self, d_model: int, vocab: Dict[str, List[str]] | None = None):
        super().__init__()
        self.vocab = vocab or PART_ATTR_VOCAB
        self.heads = nn.ModuleDict({name: nn.Linear(d_model, len(values)) for name, values in self.vocab.items()})

    def forward(self, part_tokens: torch.Tensor) -> Dict[str, torch.Tensor]:
                                                                 
        return {name: head(part_tokens) for name, head in self.heads.items()}


class LearnableAttributeTokenRepository(nn.Module):
    """Shared learnable attribute-token repository.

    The repository stores one trainable token for every value in the closed
    semantic vocabularies (dominance, motion type, axis, frequency, amplitude,
    and regularity).  Tokens are shared by all activities, which makes them
    transferable to unseen classes.  For every activity/body-part pair, the
    six selected attribute-value tokens are composed with a learnable body-part
    token and fused with the frozen LLM part description.
    """

    def __init__(
        self,
        *,
        num_parts: int,
        d_model: int,
        vocab: Dict[str, List[str]] | None = None,
        dropout: float = 0.0,
        text_mix: float = 0.5,
        diversity_margin: float = 0.2,
    ):
        super().__init__()
        self.vocab = vocab or PART_ATTR_VOCAB
        self.attr_names = list(self.vocab.keys())
        self.num_parts = int(num_parts)
        self.d_model = int(d_model)
        self.text_mix = min(1.0, max(0.0, float(text_mix)))
        self.diversity_margin = float(diversity_margin)

        self.attr_tokens = nn.ParameterDict(
            {
                name: nn.Parameter(torch.empty(len(values), self.d_model))
                for name, values in self.vocab.items()
            }
        )
        self.part_tokens = nn.Parameter(torch.empty(self.num_parts, self.d_model))
        self.attr_type_logits = nn.Parameter(torch.zeros(len(self.attr_names)))
        self.part_scale_logit = nn.Parameter(torch.tensor(0.0))
        self.dropout = nn.Dropout(float(dropout))
        self.attr_norm = nn.LayerNorm(self.d_model)
        self.composer = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.d_model, self.d_model),
        )
        self.output_norm = nn.LayerNorm(self.d_model)

        for name, values in self.vocab.items():
            self.register_buffer(
                f"_init_attr_{name}",
                torch.zeros(len(values), self.d_model),
                persistent=True,
            )
        self.register_buffer(
            "_init_part_tokens",
            torch.zeros(self.num_parts, self.d_model),
            persistent=True,
        )
        self.register_buffer("_is_initialized", torch.tensor(False), persistent=True)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for token in self.attr_tokens.values():
            nn.init.normal_(token, std=0.02)
        nn.init.normal_(self.part_tokens, std=0.02)
        for module in self.composer:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    @torch.no_grad()
    def initialize_from_text(
        self,
        *,
        attr_init: Dict[str, torch.Tensor],
        part_init: torch.Tensor,
    ) -> None:
        """Initialize trainable tokens from frozen-language embeddings."""
        if tuple(part_init.shape) != tuple(self.part_tokens.shape):
            raise ValueError(
                f"part_init shape={tuple(part_init.shape)} does not match "
                f"part_tokens={tuple(self.part_tokens.shape)}"
            )
        self.part_tokens.copy_(F.normalize(part_init.to(self.part_tokens), dim=-1))
        self._init_part_tokens.copy_(self.part_tokens)

        for name, table in self.attr_tokens.items():
            if name not in attr_init:
                raise KeyError(f"Missing initialization for attribute token table `{name}`.")
            init = attr_init[name].to(table)
            if tuple(init.shape) != tuple(table.shape):
                raise ValueError(
                    f"attr_init[{name!r}] shape={tuple(init.shape)} does not match "
                    f"token table={tuple(table.shape)}"
                )
            table.copy_(F.normalize(init, dim=-1))
            getattr(self, f"_init_attr_{name}").copy_(table)
        self._is_initialized.fill_(True)

    def _gather_value_tokens(self, targets: torch.Tensor) -> torch.Tensor:
        """Gather attribute tokens for targets [..., num_attribute_types]."""
        if targets.size(-1) != len(self.attr_names):
            raise ValueError(
                f"Expected {len(self.attr_names)} attribute ids, got shape={tuple(targets.shape)}"
            )
        rows = []
        for attr_idx, name in enumerate(self.attr_names):
            ids = targets[..., attr_idx].long()
            rows.append(self.attr_tokens[name][ids])
        return torch.stack(rows, dim=-2)                    

    def attribute_semantics(self, targets: torch.Tensor) -> torch.Tensor:
        """Compose shared value tokens into a part-conditioned attribute vector."""
        value_tokens = self.dropout(self._gather_value_tokens(targets))
        weights = torch.softmax(self.attr_type_logits, dim=0)
        shape = [1] * (value_tokens.dim() - 2) + [len(self.attr_names), 1]
        attr_summary = (value_tokens * weights.view(*shape)).sum(dim=-2)
        attr_summary = self.attr_norm(attr_summary)

                                                                            
                                     
        if targets.dim() < 2 or targets.size(-2) != self.num_parts:
            raise ValueError(
                f"Attribute targets must contain a part dimension of size {self.num_parts}; "
                f"got shape={tuple(targets.shape)}"
            )
        prefix = [1] * (targets.dim() - 2)
        part = self.part_tokens.view(*prefix, self.num_parts, self.d_model)
        part = part.expand(*targets.shape[:-2], self.num_parts, self.d_model)
        part_scale = torch.sigmoid(self.part_scale_logit)
        composed = self.composer(attr_summary + part_scale * part)
        return F.normalize(self.output_norm(composed), dim=-1)

    def compose_part_semantics(
        self,
        *,
        targets: torch.Tensor,
        base_part_text: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fuse learnable attribute composition with the LLM part embedding."""
        attr_semantics = self.attribute_semantics(targets)
        if tuple(attr_semantics.shape) != tuple(base_part_text.shape):
            raise ValueError(
                f"Attribute composition shape={tuple(attr_semantics.shape)} does not match "
                f"base part text={tuple(base_part_text.shape)}"
            )
        mixed = self.text_mix * F.normalize(base_part_text, dim=-1) + (1.0 - self.text_mix) * attr_semantics
        return F.normalize(mixed, dim=-1), attr_semantics

    def anchor_loss(self) -> torch.Tensor:
        """Keep learnable tokens close to their language initialization."""
        losses = []
        for name, table in self.attr_tokens.items():
            init = getattr(self, f"_init_attr_{name}")
            losses.append(1.0 - (F.normalize(table, dim=-1) * F.normalize(init, dim=-1)).sum(dim=-1).mean())
        losses.append(
            1.0
            - (
                F.normalize(self.part_tokens, dim=-1)
                * F.normalize(self._init_part_tokens, dim=-1)
            ).sum(dim=-1).mean()
        )
        return torch.stack(losses).mean()

    def diversity_loss(self) -> torch.Tensor:
        """Prevent values within one attribute vocabulary from collapsing."""
        losses = []
        for table in self.attr_tokens.values():
            if table.size(0) <= 1:
                continue
            x = F.normalize(table, dim=-1)
            sim = x @ x.t()
            mask = ~torch.eye(table.size(0), dtype=torch.bool, device=table.device)
            losses.append(F.relu(sim[mask] - self.diversity_margin).pow(2).mean())
        if not losses:
            return self.part_tokens.new_zeros(())
        return torch.stack(losses).mean()

    @torch.no_grad()
    def token_statistics(self) -> Dict[str, torch.Tensor]:
        pairwise = []
        drift = []
        for name, table in self.attr_tokens.items():
            x = F.normalize(table, dim=-1)
            if table.size(0) > 1:
                sim = x @ x.t()
                mask = ~torch.eye(table.size(0), dtype=torch.bool, device=table.device)
                pairwise.append(sim[mask].mean())
            init = F.normalize(getattr(self, f"_init_attr_{name}"), dim=-1)
            drift.append((x * init).sum(dim=-1).mean())
        return {
            "attr_token_pair_cos": torch.stack(pairwise).mean() if pairwise else self.part_tokens.new_zeros(()),
            "attr_token_init_cos": torch.stack(drift).mean() if drift else self.part_tokens.new_zeros(()),
            "attr_type_entropy": -(
                torch.softmax(self.attr_type_logits, dim=0)
                * torch.log_softmax(self.attr_type_logits, dim=0)
            ).sum(),
        }


class IMUDisentangler(nn.Module):

    def __init__(self, d_model: int, dropout: float = 0.2, use_bn: bool = True):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_model)
        self.use_bn = bool(use_bn)
        self.bn1_fc = nn.BatchNorm1d(d_model) if self.use_bn else nn.Identity()
        self.dropout = nn.Dropout(float(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            b, n, d = x.shape
            y = x.reshape(b * n, d)
            y = self.fc1(y)
            if self.use_bn and y.size(0) > 1:
                y = self.bn1_fc(y)
            y = F.relu(y, inplace=False)
            y = self.dropout(y)
            return y.reshape(b, n, d)
        if x.dim() == 2:
            y = self.fc1(x)
            if self.use_bn and y.size(0) > 1:
                y = self.bn1_fc(y)
            y = F.relu(y, inplace=False)
            return self.dropout(y)
        raise ValueError(f"IMUDisentangler expects [B,D] or [B,N,D], got shape={tuple(x.shape)}")


def _orthogonality_loss(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    return (z1 * z2).sum(dim=-1).pow(2).mean()


def _decorrelation_loss(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    if z1.size(0) < 2:
        return z1.new_zeros(())
    z1 = (z1 - z1.mean(dim=0, keepdim=True)) / (z1.std(dim=0, keepdim=True) + 1e-6)
    z2 = (z2 - z2.mean(dim=0, keepdim=True)) / (z2.std(dim=0, keepdim=True) + 1e-6)
    c = z1.transpose(0, 1) @ z2 / float(z1.size(0))
    return c.pow(2).mean()


class HybridBodyGraph(nn.Module):
    def __init__(self, d_model: int, num_parts: int, physical_graph: torch.Tensor, text_graph_tau: float = 0.2):
        super().__init__()
        self.num_parts = int(num_parts)
        self.text_graph_tau = float(text_graph_tau)
        self.register_buffer("a_phy", physical_graph.float())

        self.func_q = nn.Linear(d_model, d_model, bias=False)
        self.func_k = nn.Linear(d_model, d_model, bias=False)
        self.base_v = nn.Linear(d_model, d_model)
        self.base_out = nn.Linear(d_model, d_model)
        self.base_norm = nn.LayerNorm(d_model)

                                                                                  
                                                                               
        self.text_v = nn.Linear(d_model, d_model)
        self.text_out = nn.Linear(d_model, d_model)
        self.text_norm = nn.LayerNorm(d_model)
        self.text_phy_bias = nn.Parameter(torch.tensor(1.0))

        self.lambda_func = nn.Parameter(torch.tensor(0.5))

    def base_graph(self, part_feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                            
        d = part_feat.size(-1)
        q = self.func_q(part_feat)
        k = self.func_k(part_feat)
        a_func = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(d), dim=-1)
        a_base = self.a_phy.unsqueeze(0) + self.lambda_func.clamp_min(0.0) * a_func
        a_base = a_base / a_base.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        msg = torch.matmul(a_base, self.base_v(part_feat))
        out = self.base_norm(part_feat + self.base_out(msg))
        return out, a_func

    def text_graph(self, text_part: torch.Tensor) -> torch.Tensor:
                            
        text_part = F.normalize(text_part, dim=-1)
        logits = torch.matmul(text_part, text_part.transpose(-1, -2)) / max(self.text_graph_tau, 1e-6)
        logits = logits + self.text_phy_bias * self.a_phy.unsqueeze(0)
        return torch.softmax(logits, dim=-1)           

    def condition(self, part_feat: torch.Tensor, text_part: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                                                
        a_text = self.text_graph(text_part)
        b, p, d = part_feat.shape
        k = text_part.size(0)
        x = part_feat[:, None, :, :].expand(b, k, p, d)
        v = self.text_v(x)
        msg = torch.einsum("kpq,bkqd->bkpd", a_text, v)
        out = self.text_norm(x + self.text_out(msg))
        return out, a_text                      


@MODEL_REGISTRY.register("parts")
class PARTS(nn.Module):
    """PARTS: Prototype Anchored Representation of Transferable Semantics.

    The implementation combines structured part semantics, relational part
    reasoning, multilevel alignment, and prototype-guided zero-shot inference.
    It is registered under the lowercase method key ``parts``.
    """

    def __init__(self, cfg: Dict[str, Any], device: str = "cuda"):
        super().__init__()
        self.cfg = cfg
        self.device = torch.device(device)

        text_dim = int(cfg["text_hidden_dim"])
        shared_dim = int(cfg["shared_dim"])
        imu_dim = int(cfg["imu_hidden_dim"])

        self.text_encoder = TextEncoder(
            ckpt_path=cfg["imagebind_ckpt"],
            device=str(self.device),
            context_length=int(cfg.get("context_length", 77)),
            freeze=bool(cfg.get("freeze_text", True)),
        )

        self.share_text_projector = bool(cfg.get("share_text_projector", True))
        if self.share_text_projector:
            self.text_projector = Projector(text_dim, shared_dim)
            self.global_text_projector = None
            self.part_text_projector = None
            self.attr_text_projector = None
        else:
            self.text_projector = None
            self.global_text_projector = Projector(text_dim, shared_dim)
            self.part_text_projector = Projector(text_dim, shared_dim)
            self.attr_text_projector = Projector(text_dim, shared_dim)

        self.imu_encoder: nn.Module | None = None
        self.part_embed: nn.Embedding | None = None
        self.sensor_embed: nn.Embedding | None = None
        self.axis_embed: nn.Embedding | None = None
        self.ground_region_embed: nn.Embedding | None = None
        self.ground_side_embed: nn.Embedding | None = None
        self.ground_level_embed: nn.Embedding | None = None
        self.ground_role_embed: nn.Embedding | None = None
        self.grounding_context_scale = float(cfg.get("grounding_context_scale", 0.3))
        self.part_groundings: List[PartGrounding] = []
        self.part_pool = BodyPartPooling(imu_dim)
        self.global_pool = AttentionPooling(imu_dim)
        self.attr_pool = AttentionPooling(shared_dim)

        self.use_part_attr_disentangler = bool(cfg.get("use_part_attr_disentangler", True))
        dis_dropout = float(cfg.get("disentangler_dropout", cfg.get("imu_dropout", 0.2)))
        dis_use_bn = bool(cfg.get("disentangler_use_bn", True))
        self.part_disentangler = (
            IMUDisentangler(imu_dim, dropout=dis_dropout, use_bn=dis_use_bn)
            if self.use_part_attr_disentangler else nn.Identity()
        )
        self.attr_disentangler = (
            IMUDisentangler(imu_dim, dropout=dis_dropout, use_bn=dis_use_bn)
            if self.use_part_attr_disentangler else nn.Identity()
        )
        self.disentangle_loss_type = str(cfg.get("disentangle_loss_type", "orth")).lower()

        self.global_imu_projector = Projector(imu_dim, shared_dim)
        self.part_imu_projector = Projector(imu_dim, shared_dim)
        self.attr_imu_projector = Projector(imu_dim, shared_dim)
        self.part_attr_heads = PartAttributeHeads(shared_dim, PART_ATTR_VOCAB)
        self.use_learnable_attribute_tokens = bool(cfg.get("use_learnable_attribute_tokens", True))
        self.attribute_token_text_mix = float(cfg.get("attribute_token_text_mix", 0.5))
        self.attribute_token_global_mix = float(cfg.get("attribute_token_global_mix", 0.5))
        self.attribute_token_score_mix = float(cfg.get("attribute_token_score_mix", 0.5))
        self.attribute_token_alignment_weight = float(cfg.get("attribute_token_alignment_weight", 1.0))
        self.attribute_token_repository: LearnableAttributeTokenRepository | None = None
        self.graph: HybridBodyGraph | None = None

        self.num_parts = 0
        self.action_names: List[str] = []
        self.part_names: List[str] = []
        self.register_buffer("part_ids", torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer("sensor_ids", torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer("axis_ids", torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer("ground_region_ids", torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer("ground_side_ids", torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer("ground_level_ids", torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer("ground_role_ids", torch.empty(0, dtype=torch.long), persistent=False)

        self.register_buffer("raw_global_text", torch.empty(0), persistent=False)
        self.register_buffer("raw_part_text", torch.empty(0), persistent=False)
        self.register_buffer("raw_attr_text", torch.empty(0), persistent=False)
                                                                               
                                                                            
        self.register_buffer("part_attr_targets", torch.empty(0, dtype=torch.long), persistent=False)

                                                                  
                                                                                
                                                              
        self.use_semantic_part_prototypes = bool(cfg.get("use_semantic_part_prototypes", False))
        self.num_part_prototypes = int(cfg.get("num_part_prototypes", 4))
        self.proto_anchor_pull = float(cfg.get("proto_anchor_pull", 0.02))
        self.register_buffer("raw_proto_text", torch.empty(0), persistent=False)
        self.register_buffer("part_proto_action_ids", torch.empty(0, dtype=torch.long), persistent=True)
        self.register_buffer("part_prototypes", torch.empty(0), persistent=True)

    @staticmethod
    def _parse_channel_metadata(channel_list: Sequence[str], part_names: Sequence[str]):
        part2id = {_norm_name(p): i for i, p in enumerate(part_names)}
        sensor2id: Dict[str, int] = {}
        axis2id: Dict[str, int] = {}
        part_ids, sensor_ids, axis_ids = [], [], []

        for ch in channel_list:
            raw_part, raw_sensor, raw_axis = parse_channel_name(str(ch))
            part, sensor, axis = _norm_name(raw_part), _norm_name(raw_sensor), _norm_name(raw_axis)
            if not part or not sensor or not axis:
                raise ValueError(f"Bad channel name `{ch}`. Expected format part_sensor_axis.")
            if part not in part2id:
                raise ValueError(f"Channel `{ch}` has unknown part `{part}`. parts={list(part2id)}")
            if sensor not in sensor2id:
                sensor2id[sensor] = len(sensor2id)
            if axis not in axis2id:
                axis2id[axis] = len(axis2id)
            part_ids.append(part2id[part])
            sensor_ids.append(sensor2id[sensor])
            axis_ids.append(axis2id[axis])
        return part_ids, sensor_ids, axis_ids, sensor2id, axis2id

    @staticmethod
    def _ids_from_values(values: Sequence[str]) -> Tuple[List[int], Dict[str, int]]:
        vocab: Dict[str, int] = {}
        ids: List[int] = []
        for value in values:
            key = _norm_name(value).replace(" ", "_")
            if key not in vocab:
                vocab[key] = len(vocab)
            ids.append(vocab[key])
        return ids, vocab

    @staticmethod
    def _channel_grounding_metadata(
        channel_list: Sequence[str],
        part_names: Sequence[str],
        part_groundings: Sequence[PartGrounding],
    ) -> Tuple[List[int], List[int], List[int], List[int], Dict[str, int], Dict[str, int], Dict[str, int], Dict[str, int]]:
        part2id = {_norm_name(p): i for i, p in enumerate(part_names)}
        g_by_part = grounding_by_part(part_groundings)
        part_regions = []
        part_sides = []
        part_levels = []
        part_roles = []
        for p in part_names:
            g = g_by_part.get(_norm_name(p))
            if g is None:
                part_regions.append("unknown")
                part_sides.append("unknown")
                part_levels.append("unknown")
                part_roles.append("sensor_observable_motion")
            else:
                part_regions.append(g.region)
                part_sides.append(g.side)
                part_levels.append(g.level)
                part_roles.append(g.semantic_role)

        region_part_ids, region2id = PARTS._ids_from_values(part_regions)
        side_part_ids, side2id = PARTS._ids_from_values(part_sides)
        level_part_ids, level2id = PARTS._ids_from_values(part_levels)
        role_part_ids, role2id = PARTS._ids_from_values(part_roles)

        region_ids: List[int] = []
        side_ids: List[int] = []
        level_ids: List[int] = []
        role_ids: List[int] = []
        for ch in channel_list:
            raw_part = parse_channel_name(str(ch))[0]
            pid = part2id[_norm_name(raw_part)]
            region_ids.append(region_part_ids[pid])
            side_ids.append(side_part_ids[pid])
            level_ids.append(level_part_ids[pid])
            role_ids.append(role_part_ids[pid])
        return region_ids, side_ids, level_ids, role_ids, region2id, side2id, level2id, role2id

    @staticmethod
    def _physical_graph(num_parts: int) -> torch.Tensor:
        a = torch.eye(num_parts)
        for i in range(num_parts - 1):
            a[i, i + 1] = 1.0
            a[i + 1, i] = 1.0
        return a / a.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    @staticmethod
    def _select_prototype_indices(x: torch.Tensor, k: int) -> torch.Tensor:
        """Deterministic farthest-point initialization over text embeddings."""
        n = int(x.size(0))
        if n <= 0:
            raise ValueError("Cannot initialize part prototypes from an empty text bank.")
        k = max(1, int(k))
        x = F.normalize(x.float(), dim=-1)
        selected = [int(torch.argmax((x - x.mean(dim=0, keepdim=True)).pow(2).sum(dim=-1)).item())]
        while len(selected) < min(k, n):
            sim = x @ x[selected].t()
            min_dist = 1.0 - sim.max(dim=-1).values
            min_dist[selected] = -1.0
            selected.append(int(torch.argmax(min_dist).item()))
        while len(selected) < k:
            selected.append(selected[len(selected) % n])
        return torch.tensor(selected, dtype=torch.long, device=x.device)

    @staticmethod
    def _desc_for_action(desc_dict: Dict[str, Any], action: str, num_parts: int) -> List[str]:
                                                                                   
                                                                         
        if isinstance(desc_dict.get("__sentences__"), dict) and action in desc_dict["__sentences__"]:
            rows = desc_dict["__sentences__"][action]
        elif action in desc_dict:
            rows = desc_dict[action]
        else:
            rows = desc_dict.get(_norm_name(action), [])
        if len(rows) != num_parts:
            raise ValueError(f"Missing part descriptions for action `{action}`: expected {num_parts}, got {len(rows)}")
        return [str(x).strip() for x in rows]

    @staticmethod
    def _global_prompt(desc_dict: Dict[str, Any], action: str) -> str:
        prompts = desc_dict.get("__global_prompts__", {}) if isinstance(desc_dict, dict) else {}
        if isinstance(prompts, dict) and action in prompts:
            return str(prompts[action]).strip()
        return f"An IMU motion pattern of {_norm_name(action)}."

    @staticmethod
    def _attr_prompt(action: str, part_desc: Sequence[str], desc_dict: Dict[str, Any] | None = None) -> str:
        if isinstance(desc_dict, dict):
            prompts = desc_dict.get("__attr_prompts__", {})
            if isinstance(prompts, dict) and action in prompts:
                return str(prompts[action]).strip()
        desc = " ".join(part_desc)
        return f"An IMU motion pattern of {_norm_name(action)}. {desc}"

    @staticmethod
    def _part_attrs_from_sentence(sentence: str) -> Dict[str, str] | None:
        m = _DESC_RE.match(str(sentence).strip())
        if m is None:
            return None
        return {
            "dominance": m.group(2),
            "motion_type": m.group(3),
            "axis": m.group(4),
            "frequency": m.group(5),
            "amplitude": m.group(6),
            "regularity": m.group(7),
        }

    @staticmethod
    def _attr_value_id(attr_name: str, value: Any) -> int:
        vocab = PART_ATTR_VOCAB[attr_name]
        val = str(value).strip().lower().replace("_", "-")
        if val not in vocab:
            raise ValueError(f"Invalid part attribute `{attr_name}` value `{value}`. Expected one of {vocab}.")
        return vocab.index(val)

    def _build_part_attr_targets(self, desc_dict: Dict[str, Any]) -> torch.Tensor:
        """Build action-part-attribute categorical targets from prompt metadata.

        Preferred source is desc_dict["__by_action__"].  Legacy fixed sentences
        are also supported through _DESC_RE.  Failing loudly here is important:
        silently falling back to class labels is exactly what makes the attr
        branch degenerate into ln(num_seen_classes).
        """
        by_action = desc_dict.get("__by_action__", {}) if isinstance(desc_dict, dict) else {}
        by_action_norm = {_norm_name(k): v for k, v in by_action.items()} if isinstance(by_action, dict) else {}
        attr_names = list(PART_ATTR_VOCAB.keys())
        bank = torch.empty(len(self.action_names), self.num_parts, len(attr_names), dtype=torch.long)

        for a_idx, action in enumerate(self.action_names):
            action_key = _norm_name(action)
            payload = by_action_norm.get(action_key, {})
            parts_payload = payload.get("parts", {}) if isinstance(payload, dict) else {}
            parts_payload_norm = {_norm_name(k): v for k, v in parts_payload.items()} if isinstance(parts_payload, dict) else {}
            legacy_rows = self._desc_for_action(desc_dict, action, self.num_parts)

            for p_idx, part in enumerate(self.part_names):
                attrs = parts_payload_norm.get(_norm_name(part))
                if not isinstance(attrs, dict):
                    attrs = self._part_attrs_from_sentence(legacy_rows[p_idx])
                if not isinstance(attrs, dict):
                    raise ValueError(
                        f"Cannot build part-attribute target for action={action!r}, part={part!r}. "
                        "Regenerate the PARTS prompt cache or use fixed sentences matching _DESC_RE."
                    )
                for k_idx, attr_name in enumerate(attr_names):
                    bank[a_idx, p_idx, k_idx] = self._attr_value_id(attr_name, attrs.get(attr_name))
        return bank

    def _attribute_train_loss(
        self,
        attr_logits: Dict[str, torch.Tensor],
        *,
        action_ids: torch.Tensor,
        labels_action_local: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        if self.part_attr_targets.numel() == 0:
            raise RuntimeError("part_attr_targets are empty. init_imu(...) must build structured attribute targets first.")
        ids = action_ids.to(self.part_attr_targets.device).long()
                                           
        target_all = self.part_attr_targets[ids]
        target = target_all[labels_action_local.to(target_all.device).long()]

        losses: List[torch.Tensor] = []
        accs: List[torch.Tensor] = []
        stats: Dict[str, torch.Tensor] = {}
        for k_idx, attr_name in enumerate(PART_ATTR_VOCAB.keys()):
            logits = attr_logits[attr_name]
            cur_target = target[:, :, k_idx].to(logits.device)
            b, p, c = logits.shape
            loss = F.cross_entropy(logits.reshape(b * p, c), cur_target.reshape(b * p))
            acc = (logits.argmax(dim=-1) == cur_target).float().mean()
            losses.append(loss)
            accs.append(acc)
            stats[f"loss_attr_{attr_name}"] = loss.detach()
            stats[f"acc_attr_{attr_name}"] = acc.detach()

        return torch.stack(losses).mean(), torch.stack(accs).mean(), stats

    def _attribute_score(
        self,
        attr_logits: Dict[str, torch.Tensor],
        action_ids: torch.Tensor,
        *,
        z_attr_tokens: torch.Tensor | None = None,
        tau_attr: float = 0.1,
    ) -> torch.Tensor:
        """Score candidates using categorical heads and learnable tokens.

        The categorical score evaluates each structured attribute value.  The
        token score directly aligns the dedicated IMU attribute tokens with the
        candidate's composed learnable attribute semantics.  Both are converted
        to class log-probabilities before mixing so their numeric scales match.
        """
        if self.part_attr_targets.numel() == 0:
            return next(iter(attr_logits.values())).new_zeros(
                next(iter(attr_logits.values())).size(0), action_ids.numel()
            )
        ids = action_ids.to(self.part_attr_targets.device).long()
        target_all = self.part_attr_targets[ids]           
        scores: List[torch.Tensor] = []
        for k_idx, attr_name in enumerate(PART_ATTR_VOCAB.keys()):
            logits = attr_logits[attr_name]
            log_probs = F.log_softmax(logits, dim=-1)           
            target = target_all[:, :, k_idx].to(logits.device)         
            gathered = log_probs[:, None, :, :].expand(-1, target.size(0), -1, -1).gather(
                dim=-1,
                index=target[None, :, :, None].expand(logits.size(0), -1, -1, 1),
            ).squeeze(-1)
            scores.append(gathered.mean(dim=-1))
        head_score = torch.stack(scores, dim=0).mean(dim=0)         

        if (
            z_attr_tokens is None
            or not self.use_learnable_attribute_tokens
            or self.attribute_token_repository is None
        ):
            return head_score

        attr_bank = self._attribute_semantic_bank(action_ids)           
        token_cos = torch.einsum(
            "bpd,apd->bap",
            F.normalize(z_attr_tokens, dim=-1),
            F.normalize(attr_bank, dim=-1),
        ).mean(dim=-1)
        token_score = F.log_softmax(token_cos / max(float(tau_attr), 1e-6), dim=-1)
        mix = min(1.0, max(0.0, float(self.attribute_token_score_mix)))
        return (1.0 - mix) * head_score + mix * token_score

    def _attribute_token_alignment_loss(
        self,
        *,
        z_attr_tokens: torch.Tensor,
        action_ids: torch.Tensor,
        labels_action_local: torch.Tensor,
        tau_attr: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.use_learnable_attribute_tokens or self.attribute_token_repository is None:
            z = z_attr_tokens.new_zeros(())
            return z, z, z
        attr_bank = self._attribute_semantic_bank(action_ids)           
        logits = torch.einsum(
            "bpd,apd->bap",
            F.normalize(z_attr_tokens, dim=-1),
            F.normalize(attr_bank, dim=-1),
        ).mean(dim=-1) / max(float(tau_attr), 1e-6)
        loss_ce = F.cross_entropy(logits, labels_action_local)
        target = attr_bank[labels_action_local]
        loss_cos = (
            1.0
            - (
                F.normalize(z_attr_tokens, dim=-1)
                * F.normalize(target, dim=-1)
            ).sum(dim=-1)
        ).mean()
        loss = 0.5 * loss_ce + 0.5 * loss_cos
        acc = (logits.argmax(dim=-1) == labels_action_local).float().mean()
        target_cos = (
            F.normalize(z_attr_tokens, dim=-1)
            * F.normalize(target, dim=-1)
        ).sum(dim=-1).mean()
        return loss, acc, target_cos

    @torch.no_grad()
    def _encode_texts(self, texts: Sequence[str], batch_size: int = 64) -> torch.Tensor:
        outs = []
        for i in range(0, len(texts), batch_size):
            outs.append(self.text_encoder(texts=list(texts[i : i + batch_size])).detach().cpu())
        return torch.cat(outs, dim=0)

    def init_imu(
        self,
        *,
        num_channels: int,
        num_parts: int,
        window_len: int,
        pb_config: Dict[str, Any],
        action_names: List[str],
        desc_dict: Dict[str, List[str]],
        part_names: List[str],
        channel_list: Sequence[str],
        part_groundings: Sequence[Dict[str, Any] | PartGrounding] | None = None,
        dataset_name: str = "unknown",
    ) -> None:
        del pb_config
        self.action_names = list(action_names)
        self.part_names = [_norm_name(p) for p in part_names]
        self.num_parts = len(self.part_names)
        desc_groundings = desc_dict.get("__part_grounding__") if isinstance(desc_dict, dict) else None
        self.part_groundings = coerce_part_groundings(dataset_name, self.part_names, part_groundings or desc_groundings)
        if int(num_parts) != self.num_parts:
            raise ValueError(f"num_parts={num_parts} but parsed part_names={self.part_names}")

        part_ids, sensor_ids, axis_ids, sensor2id, axis2id = self._parse_channel_metadata(channel_list, self.part_names)
        (
            region_ids,
            side_ids,
            level_ids,
            role_ids,
            region2id,
            side2id,
            level2id,
            role2id,
        ) = self._channel_grounding_metadata(channel_list, self.part_names, self.part_groundings)
        self.part_ids = torch.tensor(part_ids, dtype=torch.long, device=self.device)
        self.sensor_ids = torch.tensor(sensor_ids, dtype=torch.long, device=self.device)
        self.axis_ids = torch.tensor(axis_ids, dtype=torch.long, device=self.device)
        self.ground_region_ids = torch.tensor(region_ids, dtype=torch.long, device=self.device)
        self.ground_side_ids = torch.tensor(side_ids, dtype=torch.long, device=self.device)
        self.ground_level_ids = torch.tensor(level_ids, dtype=torch.long, device=self.device)
        self.ground_role_ids = torch.tensor(role_ids, dtype=torch.long, device=self.device)

        imu_dim = int(self.cfg["imu_hidden_dim"])
        encoder_type = str(self.cfg.get("encoder_type", "tcn")).lower()
        self.imu_encoder = build_imu_encoder(
            encoder_type=encoder_type,
            num_channels=int(num_channels),
            window_len=int(window_len),
            out_dim=imu_dim,
            cfg=self.cfg,
        ).to(self.device)
        self.part_embed = nn.Embedding(self.num_parts, imu_dim).to(self.device)
        self.sensor_embed = nn.Embedding(len(sensor2id), imu_dim).to(self.device)
        self.axis_embed = nn.Embedding(len(axis2id), imu_dim).to(self.device)
        self.ground_region_embed = nn.Embedding(len(region2id), imu_dim).to(self.device)
        self.ground_side_embed = nn.Embedding(len(side2id), imu_dim).to(self.device)
        self.ground_level_embed = nn.Embedding(len(level2id), imu_dim).to(self.device)
        self.ground_role_embed = nn.Embedding(len(role2id), imu_dim).to(self.device)
        if bool(self.cfg.get("use_grounded_physical_graph", True)):
            physical_graph = build_grounded_physical_graph(self.part_groundings)
        else:
            physical_graph = self._physical_graph(self.num_parts)
        self.graph = HybridBodyGraph(
            imu_dim,
            self.num_parts,
            physical_graph,
            text_graph_tau=float(self.cfg.get("text_graph_tau", 0.2)),
        ).to(self.device)

        global_prompts, part_prompts, attr_prompts = [], [], []
        for act in self.action_names:
            rows = self._desc_for_action(desc_dict, act, self.num_parts)
            global_prompts.append(self._global_prompt(desc_dict, act))
            part_prompts.extend(rows)
            attr_prompts.append(self._attr_prompt(act, rows, desc_dict))

        self.raw_global_text = self._encode_texts(global_prompts).to(self.device)
        self.raw_part_text = self._encode_texts(part_prompts).view(len(self.action_names), self.num_parts, -1).to(self.device)
        self.raw_attr_text = self._encode_texts(attr_prompts).to(self.device)
        self.part_attr_targets = self._build_part_attr_targets(desc_dict).to(self.device)
        self._init_learnable_attribute_tokens()
        self._init_semantic_part_prototypes()

    def _check_ready(self) -> None:
        if (
            self.imu_encoder is None
            or self.part_embed is None
            or self.sensor_embed is None
            or self.axis_embed is None
            or self.graph is None
            or self.ground_region_embed is None
            or self.ground_side_embed is None
            or self.ground_level_embed is None
            or self.ground_role_embed is None
        ):
            raise RuntimeError("PARTS.init_imu(...) must be called before training or inference.")

    def _project_text(self, raw: torch.Tensor) -> torch.Tensor:
        if self.share_text_projector:
            assert self.text_projector is not None
            return self.text_projector(raw)
        assert self.global_text_projector is not None and self.part_text_projector is not None and self.attr_text_projector is not None
        raise RuntimeError("Use _text_banks for separate text projectors.")

    def _base_text_banks(self, action_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project the frozen LLM text banks before attribute-token composition."""
        ids = action_ids.to(self.raw_global_text.device).long()
        if self.share_text_projector:
            assert self.text_projector is not None
            tg = self.text_projector(self.raw_global_text[ids])
            tp = self.text_projector(self.raw_part_text[ids])
            ta = self.text_projector(self.raw_attr_text[ids])
        else:
            assert self.global_text_projector is not None and self.part_text_projector is not None and self.attr_text_projector is not None
            tg = self.global_text_projector(self.raw_global_text[ids])
            tp = self.part_text_projector(self.raw_part_text[ids])
            ta = self.attr_text_projector(self.raw_attr_text[ids])
        return F.normalize(tg, dim=-1), F.normalize(tp, dim=-1), F.normalize(ta, dim=-1)

    def _text_banks(self, action_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return global, part, and attribute semantics for candidate actions.

        When learnable attribute tokens are enabled, each candidate part text is
        explicitly composed from shared attribute-value tokens and a learnable
        body-part token, then fused with the frozen LLM part description.  The
        same shared tokens are reused for unseen classes through their
        structured attribute ids.
        """
        tg, tp_base, ta_base = self._base_text_banks(action_ids)
        if not self.use_learnable_attribute_tokens or self.attribute_token_repository is None:
            return tg, tp_base, ta_base

        ids = action_ids.to(self.part_attr_targets.device).long()
        targets = self.part_attr_targets[ids]
        tp, attr_part = self.attribute_token_repository.compose_part_semantics(
            targets=targets,
            base_part_text=tp_base,
        )
        token_global = F.normalize(attr_part.mean(dim=1), dim=-1)
        mix = min(1.0, max(0.0, float(self.attribute_token_global_mix)))
        ta = F.normalize((1.0 - mix) * ta_base + mix * token_global, dim=-1)
        return tg, tp, ta

    def _attribute_semantic_bank(self, action_ids: torch.Tensor) -> torch.Tensor:
        if not self.use_learnable_attribute_tokens or self.attribute_token_repository is None:
            _, tp, _ = self._base_text_banks(action_ids)
            return tp
        ids = action_ids.to(self.part_attr_targets.device).long()
        return self.attribute_token_repository.attribute_semantics(self.part_attr_targets[ids])

    def _project_raw_part_text(self, raw_text: torch.Tensor) -> torch.Tensor:
        if self.share_text_projector:
            assert self.text_projector is not None
            return self.text_projector(raw_text)
        assert self.part_text_projector is not None
        return self.part_text_projector(raw_text)

    def _project_raw_attr_text(self, raw_text: torch.Tensor) -> torch.Tensor:
        if self.share_text_projector:
            assert self.text_projector is not None
            return self.text_projector(raw_text)
        assert self.attr_text_projector is not None
        return self.attr_text_projector(raw_text)

    @torch.no_grad()
    def _init_learnable_attribute_tokens(self) -> None:
        if not self.use_learnable_attribute_tokens:
            self.attribute_token_repository = None
            return
        shared_dim = int(self.cfg["shared_dim"])
        repo = LearnableAttributeTokenRepository(
            num_parts=self.num_parts,
            d_model=shared_dim,
            vocab=PART_ATTR_VOCAB,
            dropout=float(self.cfg.get("attribute_token_dropout", 0.0)),
            text_mix=float(self.cfg.get("attribute_token_text_mix", 0.5)),
            diversity_margin=float(self.cfg.get("attribute_token_diversity_margin", 0.2)),
        ).to(self.device)

        attr_init: Dict[str, torch.Tensor] = {}
        for attr_name, values in PART_ATTR_VOCAB.items():
            readable = attr_name.replace("_", " ")
            prompts = [f"{value} {readable} of a body-part IMU motion" for value in values]
            raw = self._encode_texts(prompts).to(self.device)
            attr_init[attr_name] = F.normalize(self._project_raw_attr_text(raw), dim=-1)

        gmap = grounding_by_part(self.part_groundings)
        part_prompts = []
        for part in self.part_names:
            g = gmap.get(_norm_name(part))
            if g is None:
                part_prompts.append(f"wearable IMU on {part}")
            else:
                part_prompts.append(
                    f"wearable IMU on {g.anatomical_name}; {g.semantic_role}; "
                    f"{g.region}, {g.side}, {g.level}"
                )
        raw_part = self._encode_texts(part_prompts).to(self.device)
        part_init = F.normalize(self._project_raw_part_text(raw_part), dim=-1)
        repo.initialize_from_text(attr_init=attr_init, part_init=part_init)
        self.attribute_token_repository = repo

    @torch.no_grad()
    def _init_semantic_part_prototypes(self) -> None:
        if not self.use_semantic_part_prototypes:
            return
        if self.raw_part_text.numel() == 0:
            raise RuntimeError("raw_part_text must be initialized before semantic part prototypes.")

        all_ids = torch.arange(len(self.action_names), device=self.device, dtype=torch.long)
        _, composed_parts, _ = self._text_banks(all_ids)           
        raw_parts = self.raw_part_text.detach()           
        proto_raw = []
        proto_ids = []
        proto_shared = []
        for p in range(self.num_parts):
            x = composed_parts[:, p, :]
            idx = self._select_prototype_indices(x, self.num_part_prototypes).to(x.device)
            proto_ids.append(idx)
            proto_shared.append(x[idx])
            proto_raw.append(raw_parts[:, p, :][idx])
        self.part_proto_action_ids = torch.stack(proto_ids, dim=0).to(self.device)         
        self.raw_proto_text = torch.stack(proto_raw, dim=0).to(self.device)           
        self.part_prototypes = F.normalize(torch.stack(proto_shared, dim=0), dim=-1).detach()

    def _semantic_proto_bank(self) -> torch.Tensor:
                                                                            
                                                                         
                                                                             
        if self.part_proto_action_ids.numel() != 0:
            all_ids = torch.arange(len(self.action_names), device=self.device, dtype=torch.long)
            _, all_parts, _ = self._text_banks(all_ids)
            rows = []
            for p in range(self.num_parts):
                rows.append(all_parts[self.part_proto_action_ids[p], p, :])
            return F.normalize(torch.stack(rows, dim=0), dim=-1)
        if self.raw_proto_text.numel() == 0:
            return self.part_prototypes
        return F.normalize(self._project_raw_part_text(self.raw_proto_text.to(self.device)), dim=-1)

    def _prototype_logits(self, part_tokens: torch.Tensor, proto_bank: torch.Tensor, tau: float) -> torch.Tensor:
                                                              
        logits = torch.einsum("bpd,pkd->bpk", F.normalize(part_tokens, dim=-1), F.normalize(proto_bank, dim=-1))
        return logits / max(float(tau), 1e-6)

    @torch.no_grad()
    def _ema_update_part_prototypes(self, part_tokens: torch.Tensor, q_imu: torch.Tensor, momentum: float) -> None:
        if not self.use_semantic_part_prototypes or self.part_prototypes.numel() == 0:
            return
        part_tokens = F.normalize(part_tokens.detach(), dim=-1)
        q_imu = q_imu.detach()
        denom = q_imu.sum(dim=0).clamp_min(1e-6)         
        means = torch.einsum("bpk,bpd->pkd", q_imu, part_tokens) / denom.unsqueeze(-1)
        active = (q_imu.sum(dim=0) > 1e-6).unsqueeze(-1)
        m = min(0.9999, max(0.0, float(momentum)))
        updated = torch.where(active, m * self.part_prototypes + (1.0 - m) * means, self.part_prototypes)
        if self.proto_anchor_pull > 0.0 and self.raw_proto_text.numel() != 0:
            semantic = self._semantic_proto_bank().detach()
            pull = min(1.0, max(0.0, float(self.proto_anchor_pull)))
            updated = (1.0 - pull) * updated + pull * semantic
        self.part_prototypes.copy_(F.normalize(updated, dim=-1))

    def _prototype_train_losses(
        self,
        *,
        part_tokens: torch.Tensor,
        text_part: torch.Tensor,
        labels_action_local: torch.Tensor,
        tau_proto: float,
        proto_ema_momentum: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.use_semantic_part_prototypes or self.part_prototypes.numel() == 0:
            z = part_tokens.new_zeros(())
            return z, z, z, z
        semantic_proto = self._semantic_proto_bank()
        imu_logits = self._prototype_logits(part_tokens, self.part_prototypes, tau_proto)
        q_imu = torch.softmax(imu_logits, dim=-1)

        text_logits = torch.einsum("apd,pkd->apk", F.normalize(text_part, dim=-1), semantic_proto) / max(float(tau_proto), 1e-6)
        q_text_all = torch.softmax(text_logits, dim=-1)                
        q_target = q_text_all[labels_action_local].detach()           

        loss_dist = F.kl_div(torch.log_softmax(imu_logits, dim=-1), q_target, reduction="batchmean") / max(1, self.num_parts)
        hard_target = q_target.argmax(dim=-1)
        loss_con = F.cross_entropy(imu_logits.reshape(-1, imu_logits.size(-1)), hard_target.reshape(-1))
        loss_proto = loss_dist + loss_con
                                                                           
                                                                               
                                                                               
                                                                  
        target_part_text = F.normalize(text_part[labels_action_local].detach(), dim=-1)           
        loss_anchor = (1.0 - (F.normalize(part_tokens, dim=-1) * target_part_text).sum(dim=-1)).mean()

        self._ema_update_part_prototypes(part_tokens, q_imu, proto_ema_momentum)
        proto_entropy = -(q_imu * q_imu.clamp_min(1e-8).log()).sum(dim=-1).mean()
        return loss_proto, loss_anchor, proto_entropy, q_imu.max(dim=-1).values.mean()

    def _prototype_score(self, part_tokens: torch.Tensor, text_part: torch.Tensor, tau_proto: float) -> torch.Tensor:
        if not self.use_semantic_part_prototypes or self.part_prototypes.numel() == 0:
            return part_tokens.new_zeros(part_tokens.size(0), text_part.size(0))
        semantic_proto = self._semantic_proto_bank()
        q_imu = torch.softmax(self._prototype_logits(part_tokens, self.part_prototypes, tau_proto), dim=-1)           
        text_logits = torch.einsum("apd,pkd->apk", F.normalize(text_part, dim=-1), semantic_proto) / max(float(tau_proto), 1e-6)
        q_text = torch.softmax(text_logits, dim=-1)           
        q_imu_n = F.normalize(q_imu, dim=-1)
        q_text_n = F.normalize(q_text, dim=-1)
        return torch.einsum("bpk,apk->ba", q_imu_n, q_text_n) / max(1, self.num_parts)

    def _channel_context(self) -> torch.Tensor:
        base = (
            self.part_embed(self.part_ids)
            + self.sensor_embed(self.sensor_ids)
            + self.axis_embed(self.axis_ids)
        )
        if (
            self.ground_region_embed is not None
            and self.ground_side_embed is not None
            and self.ground_level_embed is not None
            and self.ground_role_embed is not None
            and self.ground_region_ids.numel() == self.part_ids.numel()
        ):
            grounded = (
                self.ground_region_embed(self.ground_region_ids)
                + self.ground_side_embed(self.ground_side_ids)
                + self.ground_level_embed(self.ground_level_ids)
                + self.ground_role_embed(self.ground_role_ids)
            )
            base = base + float(self.grounding_context_scale) * grounded
        return base

    def _encode_imu(self, imu_batch: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._check_ready()
        channel_context = self._channel_context()
        h = self.imu_encoder(imu_batch, channel_context=channel_context)
        h = h + channel_context[None, :, :]
        p0 = self.part_pool(h, self.part_ids, self.num_parts)
        p_base, a_func = self.graph.base_graph(p0)
        return p_base, a_func, self.graph.a_phy

    def _project_imu(self, p_base: torch.Tensor, text_part: torch.Tensor):
                                                                             
        z_global_raw = self.global_pool(p_base)

                                                                              
                                                                    
                                                          
        p_part = self.part_disentangler(p_base)
        p_attr = self.attr_disentangler(p_base)

        p_cond, a_text = self.graph.condition(p_part, text_part)
        z_global = F.normalize(self.global_imu_projector(z_global_raw), dim=-1)
        p_cond = F.normalize(self.part_imu_projector(p_cond), dim=-1)
        z_part_tokens = F.normalize(self.part_imu_projector(p_part), dim=-1)
        z_attr_tokens = F.normalize(self.attr_imu_projector(p_attr), dim=-1)
        z_attr = F.normalize(self.attr_pool(z_attr_tokens), dim=-1)
        attr_logits = self.part_attr_heads(z_attr_tokens)

                                                                           
                               
        z_part_summary = F.normalize(self.part_imu_projector(self.global_pool(p_part)), dim=-1)
        return z_global, p_cond, z_attr, a_text, z_part_summary, z_part_tokens, z_attr_tokens, attr_logits

    @staticmethod
    def _graph_reg(a_func: torch.Tensor, a_phy: torch.Tensor, rho: float) -> torch.Tensor:
                                                                        
                                                                                
                                                                                
                                                                                
                                 
        a_phy_b = a_phy.unsqueeze(0)
        prior = (a_func - a_phy_b).pow(2).mean()
        entropy = -(a_func * (a_func.clamp_min(1e-8).log())).sum(dim=-1).mean()
        target_entropy = -(a_phy_b * (a_phy_b.clamp_min(1e-8).log())).sum(dim=-1).mean().detach()
        entropy_match = (entropy - target_entropy).pow(2)
        return prior + float(rho) * entropy_match

    def _disentangle_reg(self, z_part: torch.Tensor, z_attr: torch.Tensor) -> torch.Tensor:
        if self.disentangle_loss_type in {"decor", "decorrelation", "barlow"}:
            return _decorrelation_loss(z_part, z_attr)
        return _orthogonality_loss(z_part, z_attr)

    def forward_train(
        self,
        *,
        imu_batch: torch.Tensor,
        labels_action_local: torch.Tensor,
        action_ids: torch.Tensor,
        lambda_part: float = 0.3,
        lambda_attr: float = 0.0,
        lambda_graph: float = 0.01,
        lambda_decor: float = 0.01,
        lambda_proto: float = 0.0,
        lambda_anchor: float = 0.0,
        lambda_attr_token_anchor: float = 0.001,
        lambda_attr_token_diversity: float = 0.001,
        graph_entropy_weight: float = 0.01,
        tau_global: float = 0.10,
        tau_part: float = 0.15,
        tau_attr: float = 0.1,
        tau_proto: float = 0.10,
        proto_ema_momentum: float = 0.99,
    ) -> Dict[str, torch.Tensor]:
        text_global, text_part, text_attr = self._text_banks(action_ids)
        p_base, a_func, a_phy = self._encode_imu(imu_batch)
        (
            z_global,
            p_cond,
            z_attr,
            _,
            z_part_summary,
            z_part_tokens,
            z_attr_tokens,
            attr_logits,
        ) = self._project_imu(p_base, text_part)

        logits_global = z_global @ text_global.t() / float(tau_global)
        loss_global = F.cross_entropy(logits_global, labels_action_local)
        acc_global = (logits_global.argmax(dim=-1) == labels_action_local).float().mean()

        part_score = (p_cond * text_part.unsqueeze(0)).sum(dim=-1).mean(dim=-1)
        logits_part = part_score / float(tau_part)
        loss_part = F.cross_entropy(logits_part, labels_action_local)
        acc_part = (logits_part.argmax(dim=-1) == labels_action_local).float().mean()

        if float(lambda_attr) > 0.0:
            loss_attr_head, acc_attr, attr_stats = self._attribute_train_loss(
                attr_logits,
                action_ids=action_ids,
                labels_action_local=labels_action_local,
            )
            loss_attr_token, acc_attr_token, attr_token_target_cos = self._attribute_token_alignment_loss(
                z_attr_tokens=z_attr_tokens,
                action_ids=action_ids,
                labels_action_local=labels_action_local,
                tau_attr=tau_attr,
            )
            loss_attr = loss_attr_head + float(self.attribute_token_alignment_weight) * loss_attr_token
        else:
            loss_attr_head = z_attr.new_zeros(())
            loss_attr_token = z_attr.new_zeros(())
            loss_attr = z_attr.new_zeros(())
            acc_attr = z_attr.new_zeros(())
            acc_attr_token = z_attr.new_zeros(())
            attr_token_target_cos = z_attr.new_zeros(())
            attr_stats = {f"acc_attr_{name}": z_attr.new_zeros(()) for name in PART_ATTR_VOCAB.keys()}
            attr_stats.update({f"loss_attr_{name}": z_attr.new_zeros(()) for name in PART_ATTR_VOCAB.keys()})

        if self.use_learnable_attribute_tokens and self.attribute_token_repository is not None:
            loss_attr_token_anchor = self.attribute_token_repository.anchor_loss()
            loss_attr_token_diversity = self.attribute_token_repository.diversity_loss()
            token_stats = self.attribute_token_repository.token_statistics()
        else:
            loss_attr_token_anchor = z_attr.new_zeros(())
            loss_attr_token_diversity = z_attr.new_zeros(())
            token_stats = {
                "attr_token_pair_cos": z_attr.new_zeros(()),
                "attr_token_init_cos": z_attr.new_zeros(()),
                "attr_type_entropy": z_attr.new_zeros(()),
            }

        loss_graph = self._graph_reg(a_func, a_phy, graph_entropy_weight)
        if float(lambda_decor) > 0.0 and self.use_part_attr_disentangler:
            loss_decor = self._disentangle_reg(z_part_summary, z_attr)
        else:
            loss_decor = z_attr.new_zeros(())
        part_attr_cos = (F.normalize(z_part_summary, dim=-1) * F.normalize(z_attr, dim=-1)).sum(dim=-1).abs().mean()

        if float(lambda_proto) > 0.0 and self.use_semantic_part_prototypes:
            loss_proto, loss_anchor, proto_entropy, proto_conf = self._prototype_train_losses(
                part_tokens=z_part_tokens,
                text_part=text_part,
                labels_action_local=labels_action_local,
                tau_proto=tau_proto,
                proto_ema_momentum=proto_ema_momentum,
            )
        else:
            loss_proto = z_attr.new_zeros(())
            loss_anchor = z_attr.new_zeros(())
            proto_entropy = z_attr.new_zeros(())
            proto_conf = z_attr.new_zeros(())

        loss = (
            loss_global
            + float(lambda_part) * loss_part
            + float(lambda_attr) * loss_attr
            + float(lambda_graph) * loss_graph
            + float(lambda_decor) * loss_decor
            + float(lambda_proto) * loss_proto
            + float(lambda_anchor) * loss_anchor
            + float(lambda_attr_token_anchor) * loss_attr_token_anchor
            + float(lambda_attr_token_diversity) * loss_attr_token_diversity
        )
        out = {
            "loss": loss,
            "loss_global": loss_global.detach(),
            "loss_part": loss_part.detach(),
            "loss_attr": loss_attr.detach(),
            "loss_attr_head": loss_attr_head.detach(),
            "loss_attr_token": loss_attr_token.detach(),
            "loss_attr_token_anchor": loss_attr_token_anchor.detach(),
            "loss_attr_token_diversity": loss_attr_token_diversity.detach(),
            "loss_graph": loss_graph.detach(),
            "loss_decor": loss_decor.detach(),
            "loss_proto": loss_proto.detach(),
            "loss_anchor": loss_anchor.detach(),
            "proto_entropy": proto_entropy.detach(),
            "proto_conf": proto_conf.detach(),
            "part_attr_cos": part_attr_cos.detach(),
            "attr_token_target_cos": attr_token_target_cos.detach(),
            "acc_global": acc_global.detach(),
            "acc_part": acc_part.detach(),
            "acc_attr": acc_attr.detach(),
            "acc_attr_token": acc_attr_token.detach(),
        }
        out.update({k: v.detach() for k, v in token_stats.items()})
        out.update(attr_stats)
        return out

    @torch.no_grad()
    def predict_with_details(
        self,
        imu_batch: torch.Tensor,
        action_ids: torch.Tensor,
        *,
        alpha: float = 1.0,
        beta: float = 0.3,
        eta: float = 0.0,
        gamma: float = 0.0,
        tau_attr: float = 0.10,
        tau_proto: float = 0.10,
    ) -> Dict[str, torch.Tensor]:
        """Return predictions and interpretable intermediate states for qualitative analysis.

        This method is intentionally detached from training: it exposes the same
        scoring terms used by ``predict`` plus part tokens, graph weights,
        prototype assignments, and part-attribute probabilities.  These tensors
        are sufficient to draw the qualitative figures in the PARTS paper:
        part-token embeddings, semantic part-prototype assignment heatmaps,
        score decompositions, activity-dependent body graphs, and attribute
        radar charts.
        """
        self.eval()
        text_global, text_part, text_attr = self._text_banks(action_ids)
        p_base, a_func, a_phy = self._encode_imu(imu_batch)
        (
            z_global,
            p_cond,
            z_attr,
            a_text,
            z_part_summary,
            z_part_tokens,
            z_attr_tokens,
            attr_logits,
        ) = self._project_imu(p_base, text_part)

        s_global = z_global @ text_global.t()
        s_part = (p_cond * text_part.unsqueeze(0)).sum(dim=-1).mean(dim=-1)
        s_attr = self._attribute_score(
            attr_logits,
            action_ids,
            z_attr_tokens=z_attr_tokens,
            tau_attr=tau_attr,
        )
        s_proto = self._prototype_score(z_part_tokens, text_part, tau_proto=tau_proto)

        score = float(alpha) * s_global + float(beta) * s_part
        if float(eta) != 0.0:
            score = score + float(eta) * s_attr
        if float(gamma) != 0.0 and self.use_semantic_part_prototypes:
            score = score + float(gamma) * s_proto

        if self.use_semantic_part_prototypes and self.part_prototypes.numel() != 0:
            q_imu = torch.softmax(self._prototype_logits(z_part_tokens, self.part_prototypes, tau_proto), dim=-1)
            semantic_proto = self._semantic_proto_bank()
            text_logits = torch.einsum(
                "apd,pkd->apk", F.normalize(text_part, dim=-1), semantic_proto
            ) / max(float(tau_proto), 1e-6)
            q_text = torch.softmax(text_logits, dim=-1)
        else:
            b, p, _ = z_part_tokens.shape
            k = int(self.num_part_prototypes)
            q_imu = z_part_tokens.new_zeros(b, p, k)
            q_text = z_part_tokens.new_zeros(action_ids.numel(), p, k)

        attr_probs = {name: torch.softmax(logits, dim=-1) for name, logits in attr_logits.items()}

        return {
            "pred_local": score.argmax(dim=-1),
            "score": score,
            "s_global": s_global,
            "s_part": s_part,
            "s_attr": s_attr,
            "s_proto": s_proto,
            "z_global": z_global,
            "z_attr": z_attr,
            "z_attr_tokens": z_attr_tokens,
            "z_part_summary": z_part_summary,
            "z_part_tokens": z_part_tokens,
            "attribute_semantic_bank": self._attribute_semantic_bank(action_ids).detach().clone(),
            "learnable_attribute_tokens": {
                name: table.detach().clone()
                for name, table in self.attribute_token_repository.attr_tokens.items()
            }
            if self.attribute_token_repository is not None
            else {},
            "learnable_part_tokens": self.attribute_token_repository.part_tokens.detach().clone()
            if self.attribute_token_repository is not None
            else z_part_tokens.new_zeros(self.num_parts, z_part_tokens.size(-1)),
            "q_imu": q_imu,
            "q_text": q_text,
            "a_func": a_func,
            "a_text": a_text,
            "a_phy": a_phy,
            "part_prototypes": self.part_prototypes.detach().clone(),
            "attr_probs": attr_probs,
            "part_attr_targets": self.part_attr_targets[action_ids.to(self.part_attr_targets.device).long()]
            if self.part_attr_targets.numel() != 0
            else z_part_tokens.new_zeros(action_ids.numel(), self.num_parts, len(PART_ATTR_VOCAB)),
        }

    @torch.no_grad()
    def predict(
        self,
        imu_batch: torch.Tensor,
        action_ids: torch.Tensor,
        *,
        alpha: float = 1.0,
        beta: float = 0.3,
        eta: float = 0.0,
        gamma: float = 0.0,
        tau_attr: float = 0.10,
        tau_proto: float = 0.10,
    ) -> torch.Tensor:
        self.eval()
        text_global, text_part, text_attr = self._text_banks(action_ids)
        p_base, _, _ = self._encode_imu(imu_batch)
        z_global, p_cond, z_attr, _, _, z_part_tokens, z_attr_tokens, attr_logits = self._project_imu(p_base, text_part)
        s_global = z_global @ text_global.t()
        s_part = (p_cond * text_part.unsqueeze(0)).sum(dim=-1).mean(dim=-1)
        score = float(alpha) * s_global + float(beta) * s_part
        if float(eta) != 0.0:
                                                                        
            s_attr = self._attribute_score(
                attr_logits,
                action_ids,
                z_attr_tokens=z_attr_tokens,
                tau_attr=tau_attr,
            )
            score = score + float(eta) * s_attr
        if float(gamma) != 0.0 and self.use_semantic_part_prototypes:
            s_proto = self._prototype_score(z_part_tokens, text_part, tau_proto=tau_proto)
            score = score + float(gamma) * s_proto
        return score.argmax(dim=-1)

    def forward(self, mode: str, **kwargs):
        if mode == "forward_train":
            return self.forward_train(**kwargs)
        if mode == "predict":
            return self.predict(**kwargs)
        raise ValueError(f"Unsupported PARTS mode: {mode}")
