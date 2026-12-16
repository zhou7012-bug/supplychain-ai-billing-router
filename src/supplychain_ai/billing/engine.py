"""Deterministic 4-tier supply-chain billing engine (mirrors Java 17 production contract)."""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_UP

from supplychain_ai.models import (
    BillingComputeRequest,
    BillingQuoteResult,
    BillingTemplate,
    BillingTier,
)

CITY_TO_PROVINCE: dict[str, str] = {
    "北京": "北京市",
    "天津": "天津市",
    "石家庄": "河北省",
    "上海": "上海市",
    "杭州": "浙江省",
    "南京": "江苏省",
    "苏州": "江苏省",
    "宁波": "浙江省",
    "广州": "广东省",
    "深圳": "广东省",
    "成都": "四川省",
    "重庆": "重庆市",
    "武汉": "湖北省",
    "沈阳": "辽宁省",
    "长春": "吉林省",
    "哈尔滨": "黑龙江省",
}

ECONOMIC_ZONES: dict[str, set[str]] = {
    "京津冀": {"北京", "天津", "石家庄"},
    "江浙沪": {"上海", "杭州", "南京", "苏州", "宁波"},
    "川渝": {"成都", "重庆"},
    "黑吉辽": {"沈阳", "长春", "哈尔滨"},
}


class TemplateConflictError(ValueError):
    """Raised when registering overlapping non-zone or economic-zone billing templates."""


def round_chargeable_weight(raw_kg: float) -> float:
    """Segmented rounding matching financial reconciliation rules.

    - <= 1kg: billed as 1.0kg
    - (1kg, 10kg]: rounded to 0.1kg precision
    - (10kg, 100kg]: rounded up to nearest 0.5kg step
    - >= 100kg: rounded to nearest integer kg
    """
    if raw_kg <= 1.0:
        return 1.0
    if raw_kg <= 10.0:
        return float(Decimal(str(raw_kg)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
    if raw_kg < 100.0:
        return math.ceil(raw_kg * 2.0) / 2.0
    return float(Decimal(str(raw_kg)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def default_templates() -> list[BillingTemplate]:
    return [
        BillingTemplate(
            template_id="TPL_INTRA_CITY",
            tier=BillingTier.INTRA_CITY,
            first_weight_price=10.0,
            continuous_weight_price=2.0,
            light_throwing_factor=6000,
        ),
        BillingTemplate(
            template_id="TPL_INTRA_PROVINCE",
            tier=BillingTier.INTRA_PROVINCE,
            first_weight_price=12.0,
            continuous_weight_price=3.0,
            light_throwing_factor=6000,
        ),
        BillingTemplate(
            template_id="TPL_ZONE_JZH",
            tier=BillingTier.ECONOMIC_ZONE,
            economic_zone="江浙沪",
            associated_cities=sorted(ECONOMIC_ZONES["江浙沪"]),
            first_weight_price=13.0,
            continuous_weight_price=3.5,
            light_throwing_factor=6000,
        ),
        BillingTemplate(
            template_id="TPL_ZONE_JJJ",
            tier=BillingTier.ECONOMIC_ZONE,
            economic_zone="京津冀",
            associated_cities=sorted(ECONOMIC_ZONES["京津冀"]),
            first_weight_price=14.0,
            continuous_weight_price=4.0,
            light_throwing_factor=6000,
        ),
        BillingTemplate(
            template_id="TPL_CROSS_PROVINCE",
            tier=BillingTier.CROSS_PROVINCE,
            first_weight_price=18.0,
            continuous_weight_price=6.0,
            light_throwing_factor=6000,
        ),
    ]


class TieredBillingEngine:
    """4-tier deterministic rate engine: intra_city -> intra_province -> economic_zone -> cross_province."""

    def __init__(self, templates: list[BillingTemplate] | None = None):
        self._templates: list[BillingTemplate] = []
        for tpl in templates or default_templates():
            self.register_template(tpl)

    def register_template(self, template: BillingTemplate) -> None:
        """Enforce non-zone template uniqueness and prevent economic-zone city overlaps."""
        for existing in self._templates:
            if template.tier != BillingTier.ECONOMIC_ZONE and existing.tier == template.tier:
                raise TemplateConflictError(f"Duplicate non-zone billing tier: {template.tier}")
            if template.tier == BillingTier.ECONOMIC_ZONE and existing.tier == BillingTier.ECONOMIC_ZONE:
                overlap = set(template.associated_cities) & set(existing.associated_cities)
                if overlap:
                    raise TemplateConflictError(
                        f"Economic-zone city conflict between '{template.template_id}' and '{existing.template_id}': {sorted(overlap)}"
                    )
        self._templates.append(template)

    def match_template(self, sender_city: str, receiver_city: str) -> BillingTemplate:
        if sender_city == receiver_city:
            return self._require_tier(BillingTier.INTRA_CITY)

        sender_prov = CITY_TO_PROVINCE.get(sender_city)
        receiver_prov = CITY_TO_PROVINCE.get(receiver_city)
        if sender_prov and sender_prov == receiver_prov:
            return self._require_tier(BillingTier.INTRA_PROVINCE)

        for tpl in self._templates:
            if tpl.tier == BillingTier.ECONOMIC_ZONE:
                cities = set(tpl.associated_cities)
                if sender_city in cities and receiver_city in cities:
                    return tpl

        return self._require_tier(BillingTier.CROSS_PROVINCE)

    def _require_tier(self, tier: BillingTier) -> BillingTemplate:
        for tpl in self._templates:
            if tpl.tier == tier:
                return tpl
        raise ValueError(f"Missing required billing template for tier '{tier}'")

    def compute(self, req: BillingComputeRequest) -> BillingQuoteResult:
        tpl = self.match_template(req.sender_city, req.receiver_city)
        dim_volume = req.length_cm * req.width_cm * req.height_cm
        effective_volume_cm3 = max(req.volume_cm3, dim_volume)
        volumetric_weight = effective_volume_cm3 / tpl.light_throwing_factor if effective_volume_cm3 > 0 else 0.0
        raw_chargeable = max(req.actual_weight_kg, volumetric_weight)
        chargeable = round_chargeable_weight(raw_chargeable)

        extra_kg = max(0.0, chargeable - 1.0)
        amount = Decimal(str(tpl.first_weight_price)) + Decimal(str(extra_kg)) * Decimal(
            str(tpl.continuous_weight_price)
        )
        total_cny = float(amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

        return BillingQuoteResult(
            status="ok",
            matched_template_id=tpl.template_id,
            matched_tier=tpl.tier,
            actual_weight_kg=req.actual_weight_kg,
            volumetric_weight_kg=round(volumetric_weight, 3),
            chargeable_weight_kg=chargeable,
            total_amount_cny=total_cny,
            light_throwing_factor=tpl.light_throwing_factor,
        )
