"""Pydantic v2 request and response schemas for TailGraph's stateless API."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


DataSourceMode = Literal["replay", "live"]
LegStatus = Literal["landed", "en_route", "scheduled"]
SlackStatus = Literal["healthy", "tight", "deficit"]
RiskTier = Literal["low", "moderate", "high", "severe"]


class FlightRecord(BaseModel):
    flight_id: str
    fl_date: str
    carrier: str
    tail_num: str
    aircraft_type: str = "B738"
    origin: str
    dest: str
    sched_dep_utc: str
    sched_arr_utc: str
    actual_dep_utc: str | None = None
    actual_arr_utc: str | None = None
    dep_delay_min: float | None = None
    arr_delay_min: float | None = None
    sched_block_min: float
    status: LegStatus = "scheduled"


class LegRiskScore(BaseModel):
    leg_number: int
    flight_id: str
    tail_num: str
    carrier: str
    aircraft_type: str
    origin: str
    dest: str
    sched_dep_utc: str
    sched_arr_utc: str
    est_dep_utc: str
    est_arr_utc: str
    sched_block_min: float
    status: LegStatus
    observed_dep_delay_min: float | None = None
    observed_arr_delay_min: float | None = None
    upstream_delay_input_min: float
    turnaround_slack_min: float
    effective_slack_min: float
    absorbed_delay_min: float
    slack_status: SlackStatus
    prob_delay_15: float
    prob_delay_45: float
    p10_delay_min: float
    p50_delay_min: float
    p90_delay_min: float
    risk_tier: RiskTier
    features: dict[str, float]


class ChainRiskResponse(BaseModel):
    tail_num: str
    mode: DataSourceMode
    provider_label: str
    live_api_configured: bool
    reference_clock_utc: str
    carrier: str
    aircraft_type: str
    headline: str
    total_legs: int
    max_prob_delay_15: float
    max_prob_delay_45: float
    peak_p50_delay_min: float
    peak_p90_delay_min: float
    total_slack_absorbed_min: float
    legs: list[LegRiskScore]


class FlightRiskResponse(BaseModel):
    flight_id: str
    tail_num: str
    mode: DataSourceMode
    provider_label: str
    live_api_configured: bool
    reference_clock_utc: str
    target_leg: LegRiskScore
    upstream_legs: list[LegRiskScore]
    downstream_legs: list[LegRiskScore]


class HourlyCongestionPoint(BaseModel):
    hour_utc: int
    label: str
    scheduled_movements: int
    congestion_ratio: float
    delayed_inbound_share: float


class HubDepartureSummary(BaseModel):
    flight_id: str
    tail_num: str
    carrier: str
    dest: str
    sched_dep_utc: str
    leg_number: int
    effective_slack_min: float
    prob_delay_15: float
    prob_delay_45: float
    p50_delay_min: float
    p90_delay_min: float
    risk_tier: RiskTier
    status: LegStatus


class HubCongestionResponse(BaseModel):
    iata: str
    mode: DataSourceMode
    provider_label: str
    live_api_configured: bool
    reference_clock_utc: str
    current_1h_movements: int
    baseline_median_hourly: float
    congestion_ratio: float
    inbound_delay_rate_1h: float
    delayed_inbound_count_1h: int
    total_inbound_count_1h: int
    active_tails_count: int
    hourly_profile: list[HourlyCongestionPoint]
    departures: list[HubDepartureSummary]


class ReplayStepRequest(BaseModel):
    step_minutes: int = Field(default=90, ge=-720, le=720)
    current_clock_utc: str | None = None
    set_clock_utc: str | None = None
    reset: bool = False
    tail_num: str | None = None
    hub_iata: str | None = None


class ReplayStepResponse(BaseModel):
    previous_clock_utc: str
    reference_clock_utc: str
    min_clock_utc: str
    max_clock_utc: str
    landed_flights: int
    en_route_flights: int
    scheduled_flights: int
    chain: ChainRiskResponse | None = None
    hub: HubCongestionResponse | None = None
