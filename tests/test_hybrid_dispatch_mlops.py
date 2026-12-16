import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from supplychain_ai.dispatch.hybrid_pool import (
    HybridDispatchPool,
    XGBoostPriorityAndDelayModel,
)
from supplychain_ai.models import DispatchOrder


class TestHybridDispatchAndMLOps(unittest.TestCase):
    def test_idempotency_and_srem_rollback_on_failure(self) -> None:
        pool = HybridDispatchPool()
        order = DispatchOrder(order_id="ORD_1001", lane_key="SH->BJ", weight_kg=120.0, volume_m3=1.2, urgency_level=4)

        # Simulate ZSet failure after SADD -> must roll back seen-set so MQ retry succeeds
        with self.assertRaises(IOError):
            pool.enqueue(order, fail_after_sadd=True)

        ok = pool.enqueue(order)
        self.assertTrue(ok["enqueued"])

        # Subsequent duplicate delivery is safely ignored
        dup = pool.enqueue(order)
        self.assertFalse(dup["enqueued"])
        self.assertEqual(dup["reason"], "duplicate_ignored")

    def test_ai_outage_degrades_to_pure_waiting_score(self) -> None:
        model = XGBoostPriorityAndDelayModel(available=False)
        pool = HybridDispatchPool(model=model)
        order = DispatchOrder(order_id="ORD_2001", lane_key="SH->BJ", weight_kg=50.0, volume_m3=0.5, waiting_seconds=3600)

        res = pool.enqueue(order)
        self.assertTrue(res["degraded_to_wait_only"])
        self.assertAlmostEqual(res["score"], 0.6321, places=3)

    def test_oversized_order_written_back_with_original_score_and_mlops_retrain(self) -> None:
        pool = HybridDispatchPool(safe_load_ratio=0.95, batch_top_n=20)
        # High-priority oversized order (980kg > 950kg safe limit of 1000kg truck)
        huge = DispatchOrder(order_id="ORD_HUGE", lane_key="SH->GZ", weight_kg=980.0, volume_m3=4.0, urgency_level=5)
        small1 = DispatchOrder(order_id="ORD_S1", lane_key="SH->GZ", weight_kg=400.0, volume_m3=2.0, urgency_level=3)
        small2 = DispatchOrder(order_id="ORD_S2", lane_key="SH->GZ", weight_kg=450.0, volume_m3=2.0, urgency_level=2)

        r_huge = pool.enqueue(huge)
        pool.enqueue(small1)
        pool.enqueue(small2)

        plan = pool.plan_dispatch(lane_key="SH->GZ", max_weight_kg=1000.0, max_volume_m3=10.0)
        # Small orders packed cleanly; huge order did NOT block the queue and kept its ORIGINAL score
        self.assertEqual(set(plan.assigned_order_ids), {"ORD_S1", "ORD_S2"})
        self.assertEqual(plan.skipped_order_ids, ["ORD_HUGE"])
        remaining = pool.lane_snapshot("SH->GZ")
        self.assertEqual(remaining, [("ORD_HUGE", r_huge["score"])])

        # MLOps loop: backfill real fulfillment label -> retrain -> hot switch model version
        pool.record_fulfillment_label(plan.plan_id, is_delayed=True)
        retrain_report = pool.trigger_offline_retrain(new_version="xgb-online-v2")
        self.assertEqual(retrain_report["active_version"], "xgb-online-v2")
        self.assertEqual(retrain_report["training_samples"], 1)


if __name__ == "__main__":
    unittest.main()
