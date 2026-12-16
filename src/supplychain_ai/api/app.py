"""FastAPI service exposing zero-hallucination billing, BERT+LLM routing, and hybrid dispatch."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from supplychain_ai.billing.agent import ZeroHallucinationQuoteAgent
from supplychain_ai.billing.engine import TieredBillingEngine
from supplychain_ai.classifier.two_stage_router import TwoStageCategoryRouter
from supplychain_ai.dispatch.hybrid_pool import HybridDispatchPool
from supplychain_ai.models import (
    BillingComputeRequest,
    BillingQuoteResult,
    ClassificationResult,
    DispatchOrder,
    DispatchPlanResult,
)


class NaturalLanguageQuoteRequest(BaseModel):
    query: str = Field(..., min_length=2)


class ClassifyItemRequest(BaseModel):
    item_text: str = Field(..., min_length=1)


class PromptReloadRequest(BaseModel):
    prompt_version: str = Field(..., min_length=1)


class DispatchPlanRequest(BaseModel):
    lane_key: str = Field(..., min_length=1)
    max_weight_kg: float = Field(..., gt=0)
    max_volume_m3: float = Field(..., gt=0)


class FulfillmentFeedbackRequest(BaseModel):
    plan_id: str
    is_delayed: bool


def create_app() -> FastAPI:
    billing_engine = TieredBillingEngine()
    quote_agent = ZeroHallucinationQuoteAgent(billing_engine)
    category_router = TwoStageCategoryRouter()
    dispatch_pool = HybridDispatchPool()

    api = FastAPI(
        title="Supply-Chain AI Billing & Fulfillment Router",
        version="1.0.0",
        description="Zero-hallucination Function Calling billing, BERT+LLM two-stage cost router, and XGBoost hybrid dispatch pool.",
    )
    api.state.billing_engine = billing_engine
    api.state.quote_agent = quote_agent
    api.state.category_router = category_router
    api.state.dispatch_pool = dispatch_pool

    @api.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "model_version": dispatch_pool.model.version}

    @api.post("/api/v1/billing/compute", response_model=BillingQuoteResult)
    def compute_billing(req: BillingComputeRequest) -> BillingQuoteResult:
        return billing_engine.compute(req)

    @api.post("/api/v1/billing/quote-nl", response_model=BillingQuoteResult)
    def quote_natural_language(req: NaturalLanguageQuoteRequest) -> BillingQuoteResult:
        return quote_agent.quote_from_natural_language(req.query)

    @api.post("/api/v1/classifier/route", response_model=ClassificationResult)
    def classify_item(req: ClassifyItemRequest) -> ClassificationResult:
        return category_router.classify(req.item_text)

    @api.post("/api/v1/classifier/prompt-reload")
    def reload_prompt(req: PromptReloadRequest) -> dict[str, str]:
        category_router.llm.update_prompt(req.prompt_version)
        return {"active_prompt_version": category_router.llm.prompt_version}

    @api.get("/api/v1/classifier/metrics")
    def classifier_metrics() -> dict[str, Any]:
        return category_router.metrics_summary()

    @api.post("/api/v1/dispatch/enqueue")
    def enqueue_order(order: DispatchOrder) -> dict[str, Any]:
        return dispatch_pool.enqueue(order)

    @api.post("/api/v1/dispatch/plan", response_model=DispatchPlanResult)
    def plan_dispatch(req: DispatchPlanRequest) -> DispatchPlanResult:
        return dispatch_pool.plan_dispatch(
            lane_key=req.lane_key,
            max_weight_kg=req.max_weight_kg,
            max_volume_m3=req.max_volume_m3,
        )

    @api.post("/api/v1/dispatch/feedback")
    def fulfillment_feedback(req: FulfillmentFeedbackRequest) -> dict[str, Any]:
        try:
            return dispatch_pool.record_fulfillment_label(req.plan_id, req.is_delayed)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.post("/api/v1/dispatch/retrain")
    def trigger_retrain(new_version: str = "xgb-online-v2") -> dict[str, Any]:
        try:
            return dispatch_pool.trigger_offline_retrain(new_version=new_version)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return api


app = create_app()
