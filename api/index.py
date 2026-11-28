"""
FastAPI Serverless entrypoint for TailGraph on Vercel (`api/index.py`).
Exposes:
  - GET  /api/health
  - GET  /api/catalog
  - GET  /api/chain/{tail_num}
  - GET  /api/flight/{flight_id}/risk
  - GET  /api/hub/{iata}/congestion
  - POST /api/replay/step
"""

from __future__ import annotations

from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from api.graph import get_rotation_graph
from api.predictor import get_predictor
from api.schemas import (
    ChainRiskResponse,
    DataSourceMode,
    FlightRiskResponse,
    HubCongestionResponse,
    ReplayStepRequest,
    ReplayStepResponse,
)
from api.sources import REPLAY_SOURCE

app = FastAPI(
    title="TailGraph API",
    description="Cascading flight delay & aircraft rotation risk predictor trained on US BTS and served globally.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check() -> dict[str, object]:
    pred = get_predictor()
    return {
        "status": "ok",
        "model": "LightGBM + Conformal CQR",
        "route_agnostic": True,
        "feature_count": len(pred.feature_names),
        "feature_names": pred.feature_names,
        "test_metrics": pred.calibration["test_metrics"],
        "conformal_cqr": pred.calibration["conformal_cqr"],
    }


@app.get("/api/catalog")
def get_catalog(
    mode: DataSourceMode = Query(default="replay"),
    clock_utc: str | None = Query(default=None),
) -> dict[str, object]:
    """Return featured aircraft rotations, global/US hubs, simulation clock bounds, and model metrics."""
    graph = get_rotation_graph(mode=mode, clock_utc=clock_utc)
    pred = get_predictor()
    batch = graph.batch

    # Build quick search index of available tails & flights in current graph
    sample_flights = sorted(list(graph.by_flight_id.keys()))[:80]
    all_tails = sorted(list(graph.by_tail.keys()))

    return {
        "mode": mode,
        "provider_label": batch.provider_label,
        "live_api_configured": batch.live_api_configured,
        "reference_clock_utc": batch.reference_clock_utc.isoformat(),
        "min_clock_utc": batch.min_clock_utc,
        "max_clock_utc": batch.max_clock_utc,
        "featured_tails": batch.featured_tails,
        "supported_hubs": batch.supported_hubs,
        "available_tails": all_tails[:60],
        "sample_flights": sample_flights,
        "model_card": {
            "feature_names": pred.feature_names,
            "conformal_cqr": pred.calibration["conformal_cqr"],
            "test_metrics": pred.calibration["test_metrics"],
            "feature_importance": pred.calibration["feature_importance_gain_share"],
            "ablations": pred.ablation["ablations"],
            "zero_shot_hub_transfer": pred.ablation["zero_shot_hub_transfer_validation"],
        },
    }


@app.get("/api/chain/{tail_num}", response_model=ChainRiskResponse)
def get_tail_chain(
    tail_num: str,
    mode: DataSourceMode = Query(default="replay"),
    hub_iata: str | None = Query(default=None),
    clock_utc: str | None = Query(default=None),
) -> ChainRiskResponse:
    graph = get_rotation_graph(mode=mode, hub_iata=hub_iata, clock_utc=clock_utc)
    try:
        return graph.get_chain_response(tail_num=tail_num, mode=mode)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/flight/{flight_id}/risk", response_model=FlightRiskResponse)
def get_flight_risk(
    flight_id: str,
    mode: DataSourceMode = Query(default="replay"),
    hub_iata: str | None = Query(default=None),
    clock_utc: str | None = Query(default=None),
) -> FlightRiskResponse:
    graph = get_rotation_graph(mode=mode, hub_iata=hub_iata, clock_utc=clock_utc)
    try:
        return graph.get_flight_risk_response(flight_id=flight_id, mode=mode)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/hub/{iata}/congestion", response_model=HubCongestionResponse)
def get_hub_congestion(
    iata: str,
    mode: DataSourceMode = Query(default="replay"),
    clock_utc: str | None = Query(default=None),
) -> HubCongestionResponse:
    graph = get_rotation_graph(mode=mode, hub_iata=iata, clock_utc=clock_utc)
    try:
        return graph.get_hub_congestion_response(iata=iata, mode=mode)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/replay/step", response_model=ReplayStepResponse)
def step_replay_clock(req: ReplayStepRequest) -> ReplayStepResponse:
    prev_dt, next_dt = REPLAY_SOURCE.step_clock(
        step_minutes=req.step_minutes,
        current_clock_utc=req.current_clock_utc,
        set_clock_utc=req.set_clock_utc,
        reset=req.reset,
    )
    graph = get_rotation_graph(mode="replay", clock_utc=next_dt.isoformat())

    landed = sum(1 for f in graph.batch.flights if f.status == "landed")
    en_route = sum(1 for f in graph.batch.flights if f.status == "en_route")
    scheduled = sum(1 for f in graph.batch.flights if f.status == "scheduled")

    chain_resp = None
    if req.tail_num and req.tail_num.upper() in graph.by_tail:
        chain_resp = graph.get_chain_response(req.tail_num, mode="replay")

    hub_resp = None
    if req.hub_iata and req.hub_iata.upper() in graph.sorted_movements:
        hub_resp = graph.get_hub_congestion_response(req.hub_iata, mode="replay")

    return ReplayStepResponse(
        previous_clock_utc=prev_dt.isoformat(),
        reference_clock_utc=next_dt.isoformat(),
        min_clock_utc=REPLAY_SOURCE.min_clock.isoformat(),
        max_clock_utc=REPLAY_SOURCE.max_clock.isoformat(),
        landed_flights=landed,
        en_route_flights=en_route,
        scheduled_flights=scheduled,
        chain=chain_resp,
        hub=hub_resp,
    )
