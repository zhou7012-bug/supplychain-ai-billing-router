"""Function Calling zero-hallucination quote agent: LLM extracts params, deterministic engine computes."""

from __future__ import annotations

import re

from supplychain_ai.billing.engine import CITY_TO_PROVINCE, TieredBillingEngine
from supplychain_ai.models import BillingComputeRequest, BillingQuoteResult

_WEIGHT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:kg|公斤|千克)", re.IGNORECASE)
_VOL_M3_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:m3|立方米|方)", re.IGNORECASE)
_ROUTE_RE = re.compile(r"从\s*([\u4e00-\u9fa5]{2,4}?)(?:市)?\s*(?:发往|寄到|到|至)\s*([\u4e00-\u9fa5]{2,4}?)(?:市)?(?:[\s，,。0-9]|$)")


def normalize_city_master_data(raw_name: str) -> str | None:
    """Master-data lookup tool (mirrors Nacos -> Java base-area service)."""
    cleaned = raw_name.strip().removesuffix("市")
    if cleaned in CITY_TO_PROVINCE:
        return cleaned
    for canonical in CITY_TO_PROVINCE:
        if canonical in cleaned or cleaned in canonical:
            return canonical
    return None


class ZeroHallucinationQuoteAgent:
    """Orchestrates: NL param extraction -> master-data lookup -> deterministic billing callback.

    Never lets an LLM perform arithmetic or invent a rate when required fields are missing.
    """

    def __init__(self, billing_engine: TieredBillingEngine):
        self.billing_engine = billing_engine

    def extract_parameters(self, query: str) -> dict[str, object]:
        sender: str | None = None
        receiver: str | None = None

        route_match = _ROUTE_RE.search(query)
        if route_match:
            sender = normalize_city_master_data(route_match.group(1))
            receiver = normalize_city_master_data(route_match.group(2))
        else:
            # Fallback ordered city mentions in master-data dictionary
            found = [
                (query.find(city), city)
                for city in CITY_TO_PROVINCE
                if city in query
            ]
            found.sort(key=lambda item: item[0])
            if len(found) >= 2:
                sender, receiver = found[0][1], found[1][1]
            elif len(found) == 1:
                sender = found[0][1]

        weight_match = _WEIGHT_RE.search(query)
        weight_kg = float(weight_match.group(1)) if weight_match else None

        vol_match = _VOL_M3_RE.search(query)
        volume_cm3 = float(vol_match.group(1)) * 1_000_000.0 if vol_match else 0.0

        return {
            "sender_city": sender,
            "receiver_city": receiver,
            "actual_weight_kg": weight_kg,
            "volume_cm3": volume_cm3,
        }

    def quote_from_natural_language(self, query: str) -> BillingQuoteResult:
        params = self.extract_parameters(query)
        missing: list[str] = []
        if not params["sender_city"]:
            missing.append("sender_city")
        if not params["receiver_city"]:
            missing.append("receiver_city")
        if not params["actual_weight_kg"]:
            missing.append("actual_weight_kg")

        if missing:
            field_labels = {
                "sender_city": "始发城市",
                "receiver_city": "目的城市",
                "actual_weight_kg": "货物重量(kg)",
            }
            readable = "、".join(field_labels[m] for m in missing)
            return BillingQuoteResult(
                status="need_clarification",
                missing_fields=missing,
                clarification_prompt=f"为确保报价与计费引擎 100% 同源无误，请补充：{readable}。",
            )

        req = BillingComputeRequest(
            sender_city=str(params["sender_city"]),
            receiver_city=str(params["receiver_city"]),
            actual_weight_kg=float(params["actual_weight_kg"]),  # type: ignore[arg-type]
            volume_cm3=float(params["volume_cm3"]),  # type: ignore[arg-type]
        )
        # Strict zero-hallucination boundary: delegate final arithmetic to deterministic engine
        return self.billing_engine.compute(req)
