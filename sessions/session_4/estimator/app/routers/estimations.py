import time
from typing import Literal, get_args

import structlog
from fastapi import APIRouter, Depends, HTTPException

from app.dependencies import get_cache, get_llm_wrapper
from app.prompts.loader import render_estimation_prompt
from app.schemas.estimation import (
    EstimationMetrics,
    EstimationRequest,
    EstimationResponse,
)
from app.services.cache import EstimationCache
from app.services.llm_wrapper import LLMWrapper

log = structlog.get_logger()

router = APIRouter(prefix="/api/v1", tags=["estimations"])

PromptVersion = Literal["v1", "v2"]
PROMPT_VERSIONS: tuple[str, ...] = get_args(PromptVersion)
DEFAULT_PROMPT_VERSION: PromptVersion = "v1"


@router.post("/estimate", response_model=EstimationResponse)
def create_estimation(
    request: EstimationRequest,
    prompt_version: PromptVersion = DEFAULT_PROMPT_VERSION,
    wrapper: LLMWrapper = Depends(get_llm_wrapper),
    cache: EstimationCache = Depends(get_cache),
) -> EstimationResponse:
    """Render the versioned prompt, call the model, return the estimate text."""
    model = wrapper.primary_model
    key = EstimationCache.make_estimate_key(
        description=request.description,
        project_type=request.project_type.value,
        detail_level=request.detail_level.value,
        output_format=request.output_format.value,
        prompt_version=prompt_version,
        model=model,
        reference_projects=(
            [p.model_dump(mode="json") for p in request.reference_projects]
            if request.reference_projects
            else None
        ),
    )

    started = time.perf_counter()
    cached = cache.get(key)
    if cached:
        metrics = None
        if cached.get("metrics"):  # old cache entries only have "text"
            lookup_ms = round((time.perf_counter() - started) * 1000)
            metrics = EstimationMetrics.model_validate(
                {**cached["metrics"], "cache_hit": True, "cost_usd": 0.0, "latency_ms": lookup_ms}
            )
        log.info(
            "estimate_served",
            prompt_version=prompt_version,
            cache="hit",
            model=model,
            cost_usd=0.0,
        )
        return EstimationResponse(
            text=cached["text"], prompt_version=prompt_version, metrics=metrics
        )

    system, user = render_estimation_prompt(request, version=prompt_version)
    try:
        result = wrapper.complete(system_prompt=system, user_message=user)
    except Exception as exc:
        log.error("estimate_failed", prompt_version=prompt_version, model=model, error=str(exc))
        raise HTTPException(status_code=502, detail="The model call failed.") from exc

    text = result["estimation"]
    usage = result.get("usage") or {}
    metrics = EstimationMetrics(
        model=result.get("model", model),
        provider=result.get("provider"),
        input_tokens=usage.get("input_tokens", 0),
        output_tokens=usage.get("output_tokens", 0),
        cost_usd=result.get("cost_usd") or 0.0,
        latency_ms=result.get("latency_ms") or 0,
        finish_reason=result.get("finish_reason"),
        cache_hit=bool(result.get("cache_hit", False)),
    )
    if metrics.finish_reason == "stop":
        cache.set(key, {"text": text, "metrics": metrics.model_dump()})
    log.info(
        "estimate_served",
        prompt_version=prompt_version,
        cache="miss",
        model=metrics.model,
        input_tokens=metrics.input_tokens,
        output_tokens=metrics.output_tokens,
        cost_usd=metrics.cost_usd,
        finish_reason=metrics.finish_reason,
    )
    if metrics.finish_reason != "stop":
        log.warning(
            "estimate_incomplete",
            finish_reason=metrics.finish_reason,
            prompt_version=prompt_version,
            model=metrics.model,
            output_tokens=metrics.output_tokens,
            cached=False,
        )
    return EstimationResponse(text=text, prompt_version=prompt_version, metrics=metrics)
