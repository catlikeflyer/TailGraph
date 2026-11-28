"""
End-to-end verification tests for TailGraph:
1. Strict transferability constraint (zero US airport/carrier/tail identifiers in model features).
2. Lean runtime dependency isolation (no duckdb, pandas, scikit-learn, or mapie in requirements.txt).
3. Native LightGBM + Conformal CQR monotonicity and latency.
4. Stateless FastAPI endpoints across Replay Mode & Global Hubs (MEX, ICN, LHR, NRT, YYZ) + time stepping.
5. AviationStack & FlightAware AeroAPI live schedule normalization adapters.
"""

from __future__ import annotations

from pathlib import Path
import time
from fastapi.testclient import TestClient

from api.graph import get_rotation_graph
from api.index import app
from api.predictor import FEATURE_ORDER, get_predictor
from api.sources import _normalize_aeroapi_payload, _normalize_aviationstack_items
from ml.features import FEATURE_NAMES, FORBIDDEN_IDENTIFIERS, assert_transferable_features

ROOT_DIR = Path(__file__).resolve().parent.parent
client = TestClient(app)


def test_strict_transferability_no_route_or_carrier_ids() -> None:
    assert list(FEATURE_ORDER) == FEATURE_NAMES
    assert_transferable_features(FEATURE_NAMES)
    for col in FEATURE_NAMES:
        assert col not in FORBIDDEN_IDENTIFIERS

    pred = get_predictor()
    assert pred.calibration["route_agnostic"] is True
    assert pred.feature_names == FEATURE_NAMES


def test_runtime_requirements_stay_strictly_lean() -> None:
    for req_file in (ROOT_DIR / "requirements.txt", ROOT_DIR / "api" / "requirements.txt"):
        content = req_file.read_text(encoding="utf-8").lower()
        for banned in ("duckdb", "pandas", "scikit-learn", "sklearn", "mapie", "pyarrow"):
            assert banned not in content, f"Forbidden heavy dependency '{banned}' found in {req_file}"
        for required in ("fastapi", "lightgbm", "numpy", "httpx", "pydantic"):
            assert required in content


def test_calibrated_quantiles_and_monotonic_probabilities() -> None:
    pred = get_predictor()
    low_risk = pred.score_features(
        {
            "prev_leg_arr_delay_min": -4.0,
            "turnaround_slack_min": 85.0,
            "effective_slack_min": 89.0,
            "leg_number_of_day": 2.0,
            "origin_inbound_delay_rate_1h": 0.05,
            "origin_congestion_ratio": 0.85,
            "dest_congestion_ratio": 0.90,
            "sched_block_min": 120.0,
            "hour_of_day": 8.0,
            "day_of_week": 2.0,
        }
    )
    severe_cascade = pred.score_features(
        {
            "prev_leg_arr_delay_min": 58.0,
            "turnaround_slack_min": 38.0,
            "effective_slack_min": -20.0,
            "leg_number_of_day": 4.0,
            "origin_inbound_delay_rate_1h": 0.55,
            "origin_congestion_ratio": 1.65,
            "dest_congestion_ratio": 1.45,
            "sched_block_min": 140.0,
            "hour_of_day": 18.0,
            "day_of_week": 5.0,
        }
    )

    for res in (low_risk, severe_cascade):
        assert res["p10_delay_min"] <= res["p50_delay_min"] <= res["p90_delay_min"]
        assert 0.0 <= res["prob_delay_45"] <= res["prob_delay_15"] <= 1.0

    # Severe upstream slack deficit must trigger markedly higher arrival delay risk
    assert severe_cascade["prob_delay_15"] > low_risk["prob_delay_15"] + 0.30
    assert severe_cascade["p50_delay_min"] > low_risk["p50_delay_min"] + 15.0


def test_in_memory_graph_millisecond_scoring_and_global_hubs() -> None:
    t0 = time.perf_counter()
    graph = get_rotation_graph(mode="replay", clock_utc="2026-11-27T09:00:00+00:00")
    chain = graph.get_chain_response("XA-AMX", mode="replay")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert elapsed_ms < 250.0
    assert chain.tail_num == "XA-AMX"
    assert chain.total_legs >= 4
    # Leg 2 effective slack reflects Leg 1's inbound arrival delay into MEX
    leg2 = chain.legs[1]
    assert leg2.origin == "MEX"
    assert leg2.effective_slack_min < leg2.turnaround_slack_min


def test_fastapi_endpoints_chain_flight_hub_and_replay_step() -> None:
    # 1. Global tail rotation endpoints
    for tail in ("XA-AMX", "HL7644", "G-XWBA", "JA891A", "C-FITU", "N841TG"):
        r = client.get(f"/api/chain/{tail}")
        assert r.status_code == 200
        body = r.json()
        assert body["tail_num"] == tail
        assert len(body["legs"]) >= 4

    # 2. Single flight blast-radius endpoint
    r_fl = client.get("/api/flight/AM680/risk")
    assert r_fl.status_code == 200
    fl_body = r_fl.json()
    assert fl_body["flight_id"] == "AM680"
    assert fl_body["tail_num"] == "XA-AMX"
    assert len(fl_body["upstream_legs"]) == 1
    assert len(fl_body["downstream_legs"]) >= 2

    # 3. Global hub congestion endpoints (MEX, ICN, LHR, NRT, YYZ)
    for hub in ("MEX", "ICN", "LHR", "NRT", "YYZ"):
        r_hub = client.get(f"/api/hub/{hub}/congestion")
        assert r_hub.status_code == 200
        h_body = r_hub.json()
        assert h_body["iata"] == hub
        assert len(h_body["hourly_profile"]) == 18
        assert len(h_body["departures"]) > 0

    # 4. Replay simulation clock step endpoint
    r_reset = client.post("/api/replay/step", json={"reset": True, "tail_num": "N841TG", "hub_iata": "ORD"})
    assert r_reset.status_code == 200
    reset_body = r_reset.json()
    assert reset_body["reference_clock_utc"].startswith("2026-11-27T11:30:00")

    r_step = client.post(
        "/api/replay/step",
        json={
            "step_minutes": 180,
            "current_clock_utc": reset_body["reference_clock_utc"],
            "tail_num": "N841TG",
            "hub_iata": "ORD",
        },
    )
    assert r_step.status_code == 200
    step_body = r_step.json()
    assert step_body["landed_flights"] >= reset_body["landed_flights"]
    assert step_body["chain"]["tail_num"] == "N841TG"
    assert step_body["hub"]["iata"] == "ORD"


def test_live_aviationstack_and_aeroapi_adapters() -> None:
    avstack_sample = [
        {
            "flight_status": "landed",
            "departure": {
                "iata": "GDL",
                "scheduled": "2026-11-27T06:30:00+00:00",
                "actual": "2026-11-27T07:05:00+00:00",
                "delay": 35,
            },
            "arrival": {
                "iata": "MEX",
                "scheduled": "2026-11-27T07:45:00+00:00",
                "actual": "2026-11-27T08:25:00+00:00",
                "delay": 40,
            },
            "airline": {"iata": "AM"},
            "flight": {"iata": "AM101"},
            "aircraft": {"registration": "XA-LIVE", "iata": "B38M"},
        },
        {
            "flight_status": "scheduled",
            "departure": {
                "iata": "MEX",
                "scheduled": "2026-11-27T08:30:00+00:00",
            },
            "arrival": {
                "iata": "CUN",
                "scheduled": "2026-11-27T10:45:00+00:00",
            },
            "airline": {"iata": "AM"},
            "flight": {"iata": "AM102"},
            "aircraft": {"registration": "XA-LIVE", "iata": "B38M"},
        },
    ]
    norm_av = _normalize_aviationstack_items(avstack_sample)
    assert len(norm_av) == 2
    assert norm_av[0].status == "landed"
    assert norm_av[0].arr_delay_min == 40.0
    assert norm_av[1].tail_num == "XA-LIVE"

    aero_sample = {
        "departures": [
            {
                "ident_iata": "KE703",
                "operator_iata": "KE",
                "registration": "HL8001",
                "aircraft_type": "B789",
                "origin": {"code_iata": "ICN"},
                "destination": {"code_iata": "NRT"},
                "scheduled_out": "2026-11-27T09:00:00Z",
                "scheduled_in": "2026-11-27T11:25:00Z",
            }
        ]
    }
    norm_aero = _normalize_aeroapi_payload(aero_sample)
    assert len(norm_aero) == 1
    assert norm_aero[0].origin == "ICN"
    assert norm_aero[0].dest == "NRT"
    assert norm_aero[0].sched_block_min == 145.0
