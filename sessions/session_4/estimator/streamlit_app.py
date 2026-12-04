"""Streamlit form client for the estimator.

Streamlit acts as an HTTP client of the FastAPI service. It shows a typed form,
validates it with the shared Pydantic contract (``EstimationRequest``), and POSTs
the JSON to ``/api/v1/estimate``. The base URL is read from
``ESTIMATOR_API_BASE_URL`` (loaded from the same ``.env`` as the API).
"""

from __future__ import annotations

import os

import httpx
import streamlit as st
from dotenv import load_dotenv
from pydantic import ValidationError

from app.schemas.estimation import (
    DetailLevel,
    EstimationRequest,
    EstimationResponse,
    OutputFormat,
    ProjectType,
)

load_dotenv()

API_BASE_URL = os.getenv("ESTIMATOR_API_BASE_URL", "http://localhost:8000")
ESTIMATE_ENDPOINT = f"{API_BASE_URL.rstrip('/')}/api/v1/estimate"

DESCRIPTION_MIN = 20
DESCRIPTION_MAX = 2000


def label(value: str) -> str:
    """Friendly label for an enum value, e.g. 'mobile_app' -> 'Mobile app'."""
    return value.replace("_", " ").capitalize()


st.set_page_config(page_title="Software Estimator", page_icon="📊")
st.title("Software Estimator")
st.caption("Describe your project, pick the options, and get an estimate.")

with st.form("estimation_form"):
    description = st.text_area(
        f"Project description ({DESCRIPTION_MIN}-{DESCRIPTION_MAX} characters)",
        height=200,
    )
    project_type = st.selectbox(
        "Project type", list(ProjectType), format_func=lambda e: label(e.value)
    )
    detail_level = st.selectbox(
        "Detail level", list(DetailLevel), format_func=lambda e: label(e.value)
    )
    output_format = st.selectbox(
        "Output format", list(OutputFormat), format_func=lambda e: label(e.value)
    )
    submitted = st.form_submit_button("Estimate")

if submitted:
    st.session_state.pop("last_result", None)
    try:
        request = EstimationRequest(
            description=description,
            project_type=project_type,
            detail_level=detail_level,
            output_format=output_format,
        )
    except ValidationError:
        st.error(
            f"Please check the form: the description must have between {DESCRIPTION_MIN} "
            f"and {DESCRIPTION_MAX} characters (now {len(description)})."
        )
    else:
        try:
            with st.spinner("Estimating..."):
                response = httpx.post(
                    ESTIMATE_ENDPOINT,
                    json=request.model_dump(mode="json"),
                    timeout=httpx.Timeout(120.0, connect=10.0),
                )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            st.error(f"Service error {exc.response.status_code}: {exc.response.text}")
        except httpx.HTTPError as exc:
            st.error(f"Could not reach the estimator at `{ESTIMATE_ENDPOINT}`: {exc}")
        else:
            # Keep the last response so the sidebar survives Streamlit reruns.
            st.session_state["last_result"] = EstimationResponse.model_validate(response.json())

last_result = st.session_state.get("last_result")
if last_result is not None:
    st.markdown(last_result.text)
    st.caption(f"Prompt version: {last_result.prompt_version}")


def show_stop_reason(reason: str | None) -> None:
    """Show the stop reason with a plain-English meaning."""
    if reason == "stop":
        st.success("Finished normally")
    elif reason == "length":
        st.warning(
            "Cut off: hit the max token limit — the end of the estimate "
            "(e.g. totals) may be missing"
        )
    elif reason == "content_filter":
        st.warning("Blocked or trimmed by the provider's safety filter")
    elif reason == "tool_calls":
        st.info("Model asked for a tool (not expected here)")
    else:
        st.write(f"Stop reason: {reason}")


with st.sidebar:
    st.header("Service")
    st.code(ESTIMATE_ENDPOINT, language="text")

    metrics = last_result.metrics if last_result else None
    if metrics is not None:
        st.header("Last call")
        st.write(f"Model: {metrics.model} ({metrics.provider or 'unknown provider'})")
        st.write(f"Tokens: {metrics.input_tokens} in / {metrics.output_tokens} out")
        st.write("Cost: 0 (from cache)" if metrics.cache_hit else f"Cost: ${metrics.cost_usd:.6f}")
        latency = metrics.latency_ms
        st.write(f"Latency: {latency} ms" if latency < 1000 else f"Latency: {latency / 1000:.1f} s")
        st.write(f"Cache hit: {'yes' if metrics.cache_hit else 'no'}")
        st.write(f"Prompt version: {last_result.prompt_version}")
        show_stop_reason(metrics.finish_reason)
