"""Hybrid priority dispatch pool (Redis Set idempotency + ZSet scoring + MLOps feedback loop)."""

from __future__ import annotations

import math
import statistics
import threading
import uuid
from dataclasses import dataclass
from typing import Any

from supplychain_ai.models import DispatchOrder, DispatchPlanResult


@dataclass
class _PoolItem:
    order: DispatchOrder
    score: float


class XGBoostPriorityAndDelayModel:
    """XGBoost scorer for dispatch priority & side-channel delay-risk warning.

    Supports graceful degradation (when unavailable, pool falls back to pure waiting score)
    and hot model version switching after offline retraining on real fulfillment labels.
    """

    def __init__(self, version: str = "xgb-baseline-v1", available: bool = True):
        self.version = version
        self.available = available
        self._delay_bias = 0.0

    def score_priority(self, order: DispatchOrder) -> float:
        if not self.available:
            raise RuntimeError("XGBoost priority scorer unavailable")
        urgency_norm = min(1.0, order.urgency_level / 5.0)
        weight_factor = min(1.0, order.weight_kg / 500.0)
        dist_factor = min(1.0, order.distance_km / 1500.0)
        return round(0.55 * urgency_norm + 0.25 * dist_factor + 0.20 * weight_factor, 4)

    def predict_delay_risk(self, snapshot: dict[str, Any]) -> float:
        """Side-channel delay probability (advisory alert only, never blocks dispatch)."""
        load_ratio = float(snapshot.get("weight_load_ratio", 0.0))
        skip_count = int(snapshot.get("skipped_count", 0))
        order_count = int(snapshot.get("order_count", 1))
        raw = 0.15 + 0.45 * load_ratio + 0.05 * min(skip_count, 5) + 0.01 * min(order_count, 20) + self._delay_bias
        return round(max(0.01, min(0.99, raw)), 4)

    def retrain_from_labeled_snapshots(self, labeled_records: list[dict[str, Any]], new_version: str) -> dict[str, Any]:
        """Offline retraining simulation using real fulfillment `is_delayed` labels."""
        if not labeled_records:
            raise ValueError("No labeled fulfillment snapshots available for retraining")
        delayed_rate = sum(1 for r in labeled_records if r.get("is_delayed")) / len(labeled_records)
        self._delay_bias = round((delayed_rate - 0.35) * 0.2, 4)
        prev = self.version
        self.version = new_version
        return {
            "previous_version": prev,
            "active_version": self.version,
            "training_samples": len(labeled_records),
            "observed_delay_rate": round(delayed_rate, 4),
        }


class HybridDispatchPool:
    """In-memory equivalent of Redis Set + regional ZSet + Redisson fair-lock + MongoDB MLOps loop."""

    def __init__(
        self,
        model: XGBoostPriorityAndDelayModel | None = None,
        safe_load_ratio: float = 0.95,
        batch_top_n: int = 20,
    ):
        self.model = model or XGBoostPriorityAndDelayModel()
        self.safe_load_ratio = safe_load_ratio
        self.batch_top_n = batch_top_n
        self._seen_orders: set[str] = set()  # Mirrors Redis Set SADD/SREM idempotency
        self._lanes: dict[str, list[_PoolItem]] = {}  # Mirrors regional Redis ZSet
        self._lane_locks: dict[str, threading.Lock] = {}  # Mirrors Redisson fair lock per lane
        self._feature_snapshots: dict[str, dict[str, Any]] = {}  # Mirrors MongoDB feature snapshots

    def _get_lane_lock(self, lane_key: str) -> threading.Lock:
        return self._lane_locks.setdefault(lane_key, threading.Lock())

    @staticmethod
    def compute_waiting_score(waiting_seconds: float) -> float:
        """Exponential anti-starvation score: 1 - exp(-wait / 3600)."""
        return round(1.0 - math.exp(-max(0.0, waiting_seconds) / 3600.0), 4)

    def compute_hybrid_score(self, order: DispatchOrder) -> tuple[float, bool]:
        wait_score = self.compute_waiting_score(order.waiting_seconds)
        try:
            xgb_score = self.model.score_priority(order)
            return round(0.8 * xgb_score + 0.2 * wait_score, 4), False
        except Exception:
            # Deterministic degradation: AI outage falls back to pure waiting score
            return wait_score, True

    def enqueue(self, order: DispatchOrder, fail_after_sadd: bool = False) -> dict[str, Any]:
        """Idempotent enqueue with automatic SREM rollback on ZSet write failure."""
        if order.order_id in self._seen_orders:
            return {"order_id": order.order_id, "enqueued": False, "reason": "duplicate_ignored"}

        self._seen_orders.add(order.order_id)
        try:
            if fail_after_sadd:
                raise IOError("Simulated ZSet write error after SADD")
            score, degraded = self.compute_hybrid_score(order)
            lane = self._lanes.setdefault(order.lane_key, [])
            lane.append(_PoolItem(order=order, score=score))
            lane.sort(key=lambda item: item.score, reverse=True)
            return {
                "order_id": order.order_id,
                "lane_key": order.lane_key,
                "enqueued": True,
                "score": score,
                "degraded_to_wait_only": degraded,
            }
        except Exception:
            # Critical reliability guarantee: SREM rollback prevents 'marked seen but dropped'
            self._seen_orders.discard(order.order_id)
            raise

    def plan_dispatch(
        self,
        lane_key: str,
        max_weight_kg: float,
        max_volume_m3: float,
    ) -> DispatchPlanResult:
        """Pull Top-N under lane fair lock, pack up to 95% capacity, write back oversized with ORIGINAL score."""
        with self._get_lane_lock(lane_key):
            lane = self._lanes.get(lane_key, [])
            weight_cap = max_weight_kg * self.safe_load_ratio
            volume_cap = max_volume_m3 * self.safe_load_ratio

            assigned: list[DispatchOrder] = []
            skipped: list[_PoolItem] = []
            used_weight = 0.0
            used_volume = 0.0
            rounds = 0

            while lane:
                rounds += 1
                batch = lane[: self.batch_top_n]
                lane = lane[self.batch_top_n :]
                loaded_in_round = 0

                for item in batch:
                    w = item.order.weight_kg
                    v = item.order.volume_m3
                    if used_weight + w <= weight_cap and used_volume + v <= volume_cap:
                        assigned.append(item.order)
                        used_weight += w
                        used_volume += v
                        loaded_in_round += 1
                    else:
                        # Write back with ORIGINAL score to prevent head-of-line blocking
                        skipped.append(item)

                if loaded_in_round == 0 or (used_weight / max_weight_kg) >= 0.98:
                    break

            # Restore skipped oversized orders with their original scores preserved
            lane.extend(skipped)
            lane.sort(key=lambda item: item.score, reverse=True)
            self._lanes[lane_key] = lane

            weights = [o.weight_kg for o in assigned]
            weight_ratio = round(used_weight / max_weight_kg, 4) if max_weight_kg else 0.0
            vol_ratio = round(used_volume / max_volume_m3, 4) if max_volume_m3 else 0.0
            plan_id = f"plan_{uuid.uuid4().hex[:10]}"

            snapshot = {
                "plan_id": plan_id,
                "lane_key": lane_key,
                "order_count": len(assigned),
                "total_weight_kg": round(used_weight, 2),
                "weight_load_ratio": weight_ratio,
                "volume_load_ratio": vol_ratio,
                "avg_weight_kg": round(statistics.mean(weights), 2) if weights else 0.0,
                "std_weight_kg": round(statistics.pstdev(weights), 2) if len(weights) > 1 else 0.0,
                "max_order_weight_share": round(max(weights) / used_weight, 4) if weights and used_weight else 0.0,
                "skipped_count": len(skipped),
                "remaining_pool_size": len(lane),
                "scan_rounds": rounds,
                "model_version": self.model.version,
                "is_delayed": None,
            }
            self._feature_snapshots[plan_id] = snapshot

            delay_prob = self.model.predict_delay_risk(snapshot)
            return DispatchPlanResult(
                plan_id=plan_id,
                lane_key=lane_key,
                assigned_order_ids=[o.order_id for o in assigned],
                skipped_order_ids=[s.order.order_id for s in skipped],
                total_weight_kg=round(used_weight, 2),
                weight_load_ratio=weight_ratio,
                total_volume_m3=round(used_volume, 3),
                volume_load_ratio=vol_ratio,
                delay_risk_probability=delay_prob,
                delay_alert=delay_prob >= 0.65,
                feature_snapshot=snapshot,
            )

    def record_fulfillment_label(self, plan_id: str, is_delayed: bool) -> dict[str, Any]:
        """Async MQ COMPLETE callback: backfill real fulfillment label into MongoDB snapshot."""
        if plan_id not in self._feature_snapshots:
            raise KeyError(f"Unknown plan_id: {plan_id}")
        self._feature_snapshots[plan_id]["is_delayed"] = is_delayed
        return self._feature_snapshots[plan_id]

    def trigger_offline_retrain(self, new_version: str = "xgb-online-v2") -> dict[str, Any]:
        labeled = [s for s in self._feature_snapshots.values() if s["is_delayed"] is not None]
        return self.model.retrain_from_labeled_snapshots(labeled, new_version=new_version)

    def lane_snapshot(self, lane_key: str) -> list[tuple[str, float]]:
        return [(item.order.order_id, item.score) for item in self._lanes.get(lane_key, [])]
