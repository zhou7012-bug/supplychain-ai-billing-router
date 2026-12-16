"""Pydantic v2 strict schemas enforcing the 'AI emits JSON, deterministic engine decides' boundary."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class BillingTier(StrEnum):
    INTRA_CITY = "intra_city"
    INTRA_PROVINCE = "intra_province"
    ECONOMIC_ZONE = "economic_zone"
    CROSS_PROVINCE = "cross_province"


class BillingTemplate(BaseModel):
    template_id: str
    tier: BillingTier
    economic_zone: str | None = None
    associated_cities: list[str] = Field(default_factory=list)
    first_weight_price: float = Field(..., gt=0)
    continuous_weight_price: float = Field(..., ge=0)
    light_throwing_factor: int = Field(default=6000, gt=0)


class BillingComputeRequest(BaseModel):
    sender_city: str
    receiver_city: str
    actual_weight_kg: float = Field(..., gt=0)
    volume_cm3: float = Field(default=0.0, ge=0)
    length_cm: float = Field(default=0.0, ge=0)
    width_cm: float = Field(default=0.0, ge=0)
    height_cm: float = Field(default=0.0, ge=0)


class BillingQuoteResult(BaseModel):
    status: str = "ok"
    missing_fields: list[str] = Field(default_factory=list)
    clarification_prompt: str | None = None
    matched_template_id: str | None = None
    matched_tier: BillingTier | None = None
    actual_weight_kg: float | None = None
    volumetric_weight_kg: float | None = None
    chargeable_weight_kg: float | None = None
    total_amount_cny: float | None = None
    light_throwing_factor: int | None = None


class ClassifyRoute(StrEnum):
    BERT_FAST_PATH = "bert_fast_path"
    LLM_FALLBACK = "llm_fallback"
    RULE_DEGRADED = "rule_degraded"


class ClassificationResult(BaseModel):
    item_text: str
    category_id: int
    category_name: str
    restricted: bool = False
    restriction_reason: str | None = None
    confidence: float = Field(..., ge=0.0, le=1.0)
    route: ClassifyRoute
    llm_tokens_used: int = 0
    latency_ms: float = 0.0
    prompt_version: str = "v1"


class DispatchOrder(BaseModel):
    order_id: str
    lane_key: str = Field(..., description="Origin->Destination region isolation key, e.g. SH->BJ")
    weight_kg: float = Field(..., gt=0)
    volume_m3: float = Field(..., gt=0)
    waiting_seconds: float = Field(default=0.0, ge=0)
    urgency_level: int = Field(default=1, ge=1, le=5)
    distance_km: float = Field(default=300.0, gt=0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class DispatchPlanResult(BaseModel):
    plan_id: str
    lane_key: str
    assigned_order_ids: list[str]
    skipped_order_ids: list[str]
    total_weight_kg: float
    weight_load_ratio: float
    total_volume_m3: float
    volume_load_ratio: float
    delay_risk_probability: float
    delay_alert: bool
    feature_snapshot: dict[str, Any]
