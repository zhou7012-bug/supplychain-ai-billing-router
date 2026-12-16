import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from supplychain_ai.billing.agent import ZeroHallucinationQuoteAgent
from supplychain_ai.billing.engine import TemplateConflictError, TieredBillingEngine
from supplychain_ai.models import BillingComputeRequest, BillingTemplate, BillingTier


class TestZeroHallucinationBilling(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = TieredBillingEngine()
        self.agent = ZeroHallucinationQuoteAgent(self.engine)

    def test_four_tier_matching_and_volumetric_rounding(self) -> None:
        # 1. Intra-city
        r1 = self.engine.compute(BillingComputeRequest(sender_city="上海", receiver_city="上海", actual_weight_kg=0.6))
        self.assertEqual(r1.matched_tier, BillingTier.INTRA_CITY)
        self.assertEqual(r1.chargeable_weight_kg, 1.0)
        self.assertEqual(r1.total_amount_cny, 10.0)

        # 2. Economic zone (江浙沪) + volumetric weight > actual weight (0.12m3 = 120000cm3 / 6000 = 20kg)
        r2 = self.engine.compute(
            BillingComputeRequest(sender_city="上海", receiver_city="杭州", actual_weight_kg=5.0, volume_cm3=120_000)
        )
        self.assertEqual(r2.matched_tier, BillingTier.ECONOMIC_ZONE)
        self.assertEqual(r2.chargeable_weight_kg, 20.0)
        self.assertEqual(r2.total_amount_cny, 79.5)  # 13 + 19 * 3.5

        # 3. Cross-province segmented 0.5kg step rounding (15.2kg -> 15.5kg)
        r3 = self.engine.compute(BillingComputeRequest(sender_city="上海", receiver_city="北京", actual_weight_kg=15.2))
        self.assertEqual(r3.matched_tier, BillingTier.CROSS_PROVINCE)
        self.assertEqual(r3.chargeable_weight_kg, 15.5)
        self.assertEqual(r3.total_amount_cny, 105.0)  # 18 + 14.5 * 6

    def test_nl_quote_matches_form_engine_100_percent(self) -> None:
        nl = self.agent.quote_from_natural_language("从上海发往北京 15.2kg 标准货运多少钱？")
        form = self.engine.compute(BillingComputeRequest(sender_city="上海", receiver_city="北京", actual_weight_kg=15.2))
        self.assertEqual(nl.status, "ok")
        self.assertEqual(nl.total_amount_cny, form.total_amount_cny)
        self.assertEqual(nl.chargeable_weight_kg, form.chargeable_weight_kg)
        self.assertEqual(nl.matched_template_id, form.matched_template_id)

    def test_missing_parameters_prompt_clarification_never_hallucinates(self) -> None:
        res = self.agent.quote_from_natural_language("帮我查下从上海发出去大概多少钱")
        self.assertEqual(res.status, "need_clarification")
        self.assertIsNone(res.total_amount_cny)
        self.assertIn("receiver_city", res.missing_fields)
        self.assertIn("actual_weight_kg", res.missing_fields)

    def test_economic_zone_city_conflict_rejected(self) -> None:
        with self.assertRaises(TemplateConflictError):
            self.engine.register_template(
                BillingTemplate(
                    template_id="TPL_ZONE_CONFLICT",
                    tier=BillingTier.ECONOMIC_ZONE,
                    economic_zone="长三角重叠区",
                    associated_cities=["上海", "合肥"],
                    first_weight_price=15.0,
                    continuous_weight_price=4.0,
                )
            )


if __name__ == "__main__":
    unittest.main()
