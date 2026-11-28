"""
Pure-Python In-Memory Aircraft Rotation Graph & Hub Congestion Engine.
Constructs `tail_num` chains (`Leg 1 -> Leg 2 -> Leg 3`) and 1-hour airport congestion
windows in milliseconds using `bisect` over sorted epoch arrays + TTL `@lru_cache`.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import statistics
import time

from api.predictor import TailGraphPredictor, get_predictor
from api.schemas import (
    ChainRiskResponse,
    DataSourceMode,
    FlightRecord,
    FlightRiskResponse,
    HourlyCongestionPoint,
    HubCongestionResponse,
    HubDepartureSummary,
    LegRiskScore,
    RiskTier,
    SlackStatus,
)
from api.sources import FlightDataBatch, get_data_source, parse_iso_utc

MIN_TURN_BUFFER_MIN = 28.0


@dataclass(frozen=True)
class IndexedFlight:
    record: FlightRecord
    sched_dep_dt: datetime
    sched_arr_dt: datetime
    sched_dep_epoch: float
    sched_arr_epoch: float
    actual_dep_epoch: float | None
    actual_arr_epoch: float | None


def _classify_risk(prob_15: float, prob_45: float, p50_min: float) -> RiskTier:
    if prob_45 >= 0.45 or prob_15 >= 0.78 or p50_min >= 40.0:
        return "severe"
    if prob_45 >= 0.25 or prob_15 >= 0.52 or p50_min >= 22.0:
        return "high"
    if prob_15 >= 0.28 or p50_min >= 10.0:
        return "moderate"
    return "low"


def _classify_slack(effective_slack_min: float) -> SlackStatus:
    if effective_slack_min < 35.0:
        return "deficit"
    if effective_slack_min < 52.0:
        return "tight"
    return "healthy"


class InMemoryRotationGraph:
    """
    Lightweight, database-free directed temporal graph of aircraft tail rotations and
    airport movement banks. Designed for <5 ms cold build and <1 ms chain scoring on Vercel.
    """

    def __init__(self, batch: FlightDataBatch, predictor: TailGraphPredictor | None = None) -> None:
        self.batch = batch
        self.predictor = predictor or get_predictor()
        self.clock_dt = batch.reference_clock_utc
        self.clock_epoch = self.clock_dt.timestamp()

        self.by_tail: dict[str, list[IndexedFlight]] = defaultdict(list)
        self.by_flight_id: dict[str, list[IndexedFlight]] = defaultdict(list)
        self.departures_by_hub: dict[str, list[IndexedFlight]] = defaultdict(list)
        self.arrivals_by_hub: dict[str, list[IndexedFlight]] = defaultdict(list)

        movement_epochs_by_hub: dict[str, list[float]] = defaultdict(list)
        hourly_counts_by_hub: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))

        for rec in batch.flights:
            s_dep_dt = parse_iso_utc(rec.sched_dep_utc)
            s_arr_dt = parse_iso_utc(rec.sched_arr_utc)
            s_dep_ep = s_dep_dt.timestamp()
            s_arr_ep = s_arr_dt.timestamp()
            a_dep_ep = parse_iso_utc(rec.actual_dep_utc).timestamp() if rec.actual_dep_utc else None
            a_arr_ep = parse_iso_utc(rec.actual_arr_utc).timestamp() if rec.actual_arr_utc else None

            node = IndexedFlight(
                record=rec,
                sched_dep_dt=s_dep_dt,
                sched_arr_dt=s_arr_dt,
                sched_dep_epoch=s_dep_ep,
                sched_arr_epoch=s_arr_ep,
                actual_dep_epoch=a_dep_ep,
                actual_arr_epoch=a_arr_ep,
            )

            tail_key = rec.tail_num.upper()
            fl_key = rec.flight_id.upper()
            orig_key = rec.origin.upper()
            dest_key = rec.dest.upper()

            self.by_tail[tail_key].append(node)
            self.by_flight_id[fl_key].append(node)
            self.departures_by_hub[orig_key].append(node)
            self.arrivals_by_hub[dest_key].append(node)

            movement_epochs_by_hub[orig_key].append(s_dep_ep)
            movement_epochs_by_hub[dest_key].append(s_arr_ep)

            dep_hr_bucket = int(s_dep_ep // 3600)
            arr_hr_bucket = int(s_arr_ep // 3600)
            hourly_counts_by_hub[orig_key][dep_hr_bucket] += 1
            hourly_counts_by_hub[dest_key][arr_hr_bucket] += 1

        for tail_key in self.by_tail:
            self.by_tail[tail_key].sort(key=lambda n: n.sched_dep_epoch)
        for fl_key in self.by_flight_id:
            self.by_flight_id[fl_key].sort(key=lambda n: n.sched_dep_epoch)
        for hub_key in self.departures_by_hub:
            self.departures_by_hub[hub_key].sort(key=lambda n: n.sched_dep_epoch)
        for hub_key in self.arrivals_by_hub:
            self.arrivals_by_hub[hub_key].sort(key=lambda n: n.sched_arr_epoch)

        self.sorted_movements: dict[str, list[float]] = {}
        self.baseline_median_hourly: dict[str, float] = {}
        for hub_key, epochs in movement_epochs_by_hub.items():
            epochs.sort()
            self.sorted_movements[hub_key] = epochs
            counts = list(hourly_counts_by_hub[hub_key].values())
            med = float(statistics.median(counts)) if counts else 1.0
            self.baseline_median_hourly[hub_key] = max(med, 1.0)

        self.arr_epochs_by_hub: dict[str, list[float]] = {
            hub_key: [n.sched_arr_epoch for n in nodes]
            for hub_key, nodes in self.arrivals_by_hub.items()
        }

        self._scored_chain_cache: dict[str, list[LegRiskScore]] = {}
        self._featured_meta: dict[str, dict[str, str]] = {
            str(item["tail_num"]).upper(): item for item in batch.featured_tails
        }

    def _window_movements(self, airport: str, center_epoch: float) -> tuple[int, float, float]:
        """Return (count_1h, baseline_median, congestion_ratio) in [center - 30m, center + 30m)."""
        arr = self.sorted_movements.get(airport.upper())
        baseline = self.baseline_median_hourly.get(airport.upper(), 1.0)
        if not arr:
            return 0, baseline, 0.0
        lo = bisect_left(arr, center_epoch - 1800.0)
        hi = bisect_left(arr, center_epoch + 1800.0)
        cnt = max(0, hi - lo)
        return cnt, baseline, round(cnt / baseline, 4)

    def _inbound_delay_stats_1h(
        self,
        airport: str,
        at_epoch: float,
        exclude_flight_id: str | None = None,
    ) -> tuple[float, int, int]:
        """
        Compute causal rolling 1-hour inbound delay share in [at_epoch - 60m, at_epoch).
        Mirrors `ml/features.py` exactly with zero future leakage.
        """
        hub = airport.upper()
        arr_epochs = self.arr_epochs_by_hub.get(hub)
        if not arr_epochs:
            return 0.0, 0, 0
        arr_nodes = self.arrivals_by_hub[hub]

        lo = bisect_left(arr_epochs, at_epoch - 3600.0)
        hi = bisect_left(arr_epochs, at_epoch)

        vis_cutoff = min(at_epoch, self.clock_epoch)
        delayed = 0
        total = 0

        for idx in range(lo, hi):
            ib = arr_nodes[idx]
            if exclude_flight_id and ib.record.flight_id == exclude_flight_id:
                continue
            total += 1
            rec = ib.record
            is_delayed = False
            if ib.actual_arr_epoch is not None and ib.actual_arr_epoch <= vis_cutoff and rec.arr_delay_min is not None:
                is_delayed = rec.arr_delay_min > 15.0
            elif vis_cutoff - ib.sched_arr_epoch > 900.0:
                # Overdue by >15m without landing confirmation by visibility cutoff
                is_delayed = True
            elif rec.dep_delay_min is not None and (ib.actual_dep_epoch is None or ib.actual_dep_epoch <= vis_cutoff):
                is_delayed = rec.dep_delay_min > 15.0

            if is_delayed:
                delayed += 1

        rate = round(delayed / total, 4) if total > 0 else 0.0
        return rate, delayed, total

    def score_tail_legs(self, tail_num: str) -> list[LegRiskScore]:
        """
        Score an aircraft's full daily rotation (`Leg 1 -> Leg 2 -> Leg 3 -> ...`),
        recursively propagating observed or predicted median (`p50`) arrival delays
        across turnarounds.
        """
        key = tail_num.upper().strip()
        if key in self._scored_chain_cache:
            return self._scored_chain_cache[key]

        nodes = self.by_tail.get(key)
        if not nodes:
            raise KeyError(f"Aircraft tail '{tail_num}' not found in current {self.batch.provider_label} graph.")

        scored_legs: list[LegRiskScore] = []
        prev_sched_arr_ep: float | None = None
        prev_propagated_arr_delay: float = 0.0

        for idx, node in enumerate(nodes, start=1):
            rec = node.record
            if prev_sched_arr_ep is None:
                turn_slack = 180.0
                eff_slack = 180.0
                absorbed = 0.0
            else:
                raw_slack = (node.sched_dep_epoch - prev_sched_arr_ep) / 60.0
                turn_slack = round(max(-60.0, min(360.0, raw_slack)), 1)
                eff_slack = round(max(-180.0, min(360.0, turn_slack - prev_propagated_arr_delay)), 1)
                usable_buffer = max(0.0, turn_slack - MIN_TURN_BUFFER_MIN)
                absorbed = round(min(max(0.0, prev_propagated_arr_delay), usable_buffer), 1)

            ib_rate, _, _ = self._inbound_delay_stats_1h(
                rec.origin,
                node.sched_dep_epoch,
                exclude_flight_id=rec.flight_id,
            )
            _, _, orig_cong = self._window_movements(rec.origin, node.sched_dep_epoch)
            _, _, dest_cong = self._window_movements(rec.dest, node.sched_arr_epoch)

            features: dict[str, float] = {
                "prev_leg_arr_delay_min": round(prev_propagated_arr_delay, 2),
                "turnaround_slack_min": round(turn_slack, 2),
                "effective_slack_min": round(eff_slack, 2),
                "leg_number_of_day": float(idx),
                "origin_inbound_delay_rate_1h": ib_rate,
                "origin_congestion_ratio": orig_cong,
                "dest_congestion_ratio": dest_cong,
                "sched_block_min": round(float(rec.sched_block_min), 2),
                "hour_of_day": float(node.sched_dep_dt.hour),
                "day_of_week": float(node.sched_dep_dt.isoweekday()),
            }

            pred = self.predictor.score_features(features)

            if rec.status == "landed" and rec.arr_delay_min is not None:
                actual_arr = round(float(rec.arr_delay_min), 1)
                p10 = actual_arr
                p50 = actual_arr
                p90 = actual_arr
                prob_15 = 1.0 if actual_arr > 15.0 else 0.0
                prob_45 = 1.0 if actual_arr > 45.0 else 0.0
                est_dep_min = float(rec.dep_delay_min or 0.0)
                est_arr_min = actual_arr
            elif rec.status == "en_route" and rec.dep_delay_min is not None:
                # Blend model quantile width with realized pushback/takeoff delay for airborne legs
                obs_dep = float(rec.dep_delay_min)
                airborne_shift = obs_dep - max(0.0, prev_propagated_arr_delay - absorbed)
                p50 = round(max(-20.0, pred["p50_delay_min"] + 0.65 * airborne_shift), 1)
                half_lo = max(4.0, (pred["p50_delay_min"] - pred["p10_delay_min"]) * 0.6)
                half_hi = max(5.0, (pred["p90_delay_min"] - pred["p50_delay_min"]) * 0.6)
                p10 = round(p50 - half_lo, 1)
                p90 = round(p50 + half_hi, 1)
                prob_15 = round(min(0.99, max(pred["prob_delay_15"], 0.85 if p50 > 18.0 else 0.08)), 4)
                prob_45 = round(min(prob_15, max(pred["prob_delay_45"], 0.80 if p50 > 48.0 else 0.02)), 4)
                est_dep_min = obs_dep
                est_arr_min = p50
            else:
                p10 = pred["p10_delay_min"]
                p50 = pred["p50_delay_min"]
                p90 = pred["p90_delay_min"]
                prob_15 = pred["prob_delay_15"]
                prob_45 = pred["prob_delay_45"]
                # If gate hold is already observed past scheduled departure
                if rec.dep_delay_min is not None and rec.dep_delay_min > p50:
                    shift = rec.dep_delay_min - p50
                    p10 = round(p10 + shift * 0.8, 1)
                    p50 = round(rec.dep_delay_min, 1)
                    p90 = round(p90 + shift, 1)
                est_dep_min = round(max(0.0, p50), 1) if rec.dep_delay_min is None else float(rec.dep_delay_min)
                est_arr_min = p50

            est_dep_dt = node.sched_dep_dt + timedelta(minutes=est_dep_min)
            est_arr_dt = node.sched_arr_dt + timedelta(minutes=est_arr_min)

            leg_score = LegRiskScore(
                leg_number=idx,
                flight_id=rec.flight_id,
                tail_num=rec.tail_num,
                carrier=rec.carrier,
                aircraft_type=rec.aircraft_type,
                origin=rec.origin,
                dest=rec.dest,
                sched_dep_utc=rec.sched_dep_utc,
                sched_arr_utc=rec.sched_arr_utc,
                est_dep_utc=est_dep_dt.isoformat(),
                est_arr_utc=est_arr_dt.isoformat(),
                sched_block_min=rec.sched_block_min,
                status=rec.status,
                observed_dep_delay_min=rec.dep_delay_min,
                observed_arr_delay_min=rec.arr_delay_min,
                upstream_delay_input_min=round(prev_propagated_arr_delay, 1),
                turnaround_slack_min=turn_slack,
                effective_slack_min=eff_slack,
                absorbed_delay_min=absorbed,
                slack_status=_classify_slack(eff_slack),
                prob_delay_15=prob_15,
                prob_delay_45=prob_45,
                p10_delay_min=p10,
                p50_delay_min=p50,
                p90_delay_min=p90,
                risk_tier=_classify_risk(prob_15, prob_45, p50),
                features=features,
            )
            scored_legs.append(leg_score)

            prev_sched_arr_ep = node.sched_arr_epoch
            prev_propagated_arr_delay = p50

        self._scored_chain_cache[key] = scored_legs
        return scored_legs

    def get_chain_response(self, tail_num: str, mode: DataSourceMode) -> ChainRiskResponse:
        legs = self.score_tail_legs(tail_num)
        first = legs[0]
        meta = self._featured_meta.get(first.tail_num.upper(), {})
        route_str = " -> ".join([first.origin] + [lg.dest for lg in legs])
        headline = meta.get("headline") or f"Rotation {route_str}"

        return ChainRiskResponse(
            tail_num=first.tail_num,
            mode=mode,
            provider_label=self.batch.provider_label,
            live_api_configured=self.batch.live_api_configured,
            reference_clock_utc=self.clock_dt.isoformat(),
            carrier=first.carrier,
            aircraft_type=first.aircraft_type,
            headline=headline,
            total_legs=len(legs),
            max_prob_delay_15=round(max(lg.prob_delay_15 for lg in legs), 4),
            max_prob_delay_45=round(max(lg.prob_delay_45 for lg in legs), 4),
            peak_p50_delay_min=round(max(lg.p50_delay_min for lg in legs), 1),
            peak_p90_delay_min=round(max(lg.p90_delay_min for lg in legs), 1),
            total_slack_absorbed_min=round(sum(lg.absorbed_delay_min for lg in legs), 1),
            legs=legs,
        )

    def get_flight_risk_response(self, flight_id: str, mode: DataSourceMode) -> FlightRiskResponse:
        fl_key = flight_id.upper().strip()
        matches = self.by_flight_id.get(fl_key)
        if not matches:
            raise KeyError(f"Flight '{flight_id}' not found in {self.batch.provider_label} graph.")

        target_node = matches[0]
        full_chain = self.score_tail_legs(target_node.record.tail_num)

        target_idx = next(
            (i for i, lg in enumerate(full_chain) if lg.flight_id.upper() == fl_key),
            0,
        )
        return FlightRiskResponse(
            flight_id=full_chain[target_idx].flight_id,
            tail_num=full_chain[target_idx].tail_num,
            mode=mode,
            provider_label=self.batch.provider_label,
            live_api_configured=self.batch.live_api_configured,
            reference_clock_utc=self.clock_dt.isoformat(),
            target_leg=full_chain[target_idx],
            upstream_legs=full_chain[:target_idx],
            downstream_legs=full_chain[target_idx + 1 :],
        )

    def get_hub_congestion_response(self, iata: str, mode: DataSourceMode) -> HubCongestionResponse:
        hub = iata.upper().strip()
        if hub not in self.sorted_movements and hub not in self.departures_by_hub:
            raise KeyError(f"Hub '{iata}' has no flights in the active graph.")

        cur_moves, baseline, cur_ratio = self._window_movements(hub, self.clock_epoch)
        ib_rate, ib_delayed, ib_total = self._inbound_delay_stats_1h(hub, self.clock_epoch)

        day_anchor = self.clock_dt.replace(hour=0, minute=0, second=0, microsecond=0)
        hourly_profile: list[HourlyCongestionPoint] = []
        for hr in range(5, 23):
            center_dt = day_anchor + timedelta(hours=hr, minutes=30)
            c_ep = center_dt.timestamp()
            m_cnt, _, m_ratio = self._window_movements(hub, c_ep)
            h_ib_rate, _, _ = self._inbound_delay_stats_1h(hub, c_ep + 1800.0)
            hourly_profile.append(
                HourlyCongestionPoint(
                    hour_utc=hr,
                    label=f"{hr:02d}:00",
                    scheduled_movements=m_cnt,
                    congestion_ratio=m_ratio,
                    delayed_inbound_share=h_ib_rate,
                )
            )

        dep_nodes = self.departures_by_hub.get(hub, [])
        active_tails = {n.record.tail_num for n in dep_nodes} | {
            n.record.tail_num for n in self.arrivals_by_hub.get(hub, [])
        }

        departures_summary: list[HubDepartureSummary] = []
        for node in dep_nodes:
            chain = self.score_tail_legs(node.record.tail_num)
            leg = next((lg for lg in chain if lg.flight_id == node.record.flight_id), None)
            if leg is None:
                continue
            departures_summary.append(
                HubDepartureSummary(
                    flight_id=leg.flight_id,
                    tail_num=leg.tail_num,
                    carrier=leg.carrier,
                    dest=leg.dest,
                    sched_dep_utc=leg.sched_dep_utc,
                    leg_number=leg.leg_number,
                    effective_slack_min=leg.effective_slack_min,
                    prob_delay_15=leg.prob_delay_15,
                    prob_delay_45=leg.prob_delay_45,
                    p50_delay_min=leg.p50_delay_min,
                    p90_delay_min=leg.p90_delay_min,
                    risk_tier=leg.risk_tier,
                    status=leg.status,
                )
            )

        # Sort upcoming/en-route highest-risk departures first, then landed
        departures_summary.sort(
            key=lambda d: (1 if d.status == "landed" else 0, -d.prob_delay_15, -d.p90_delay_min)
        )

        return HubCongestionResponse(
            iata=hub,
            mode=mode,
            provider_label=self.batch.provider_label,
            live_api_configured=self.batch.live_api_configured,
            reference_clock_utc=self.clock_dt.isoformat(),
            current_1h_movements=cur_moves,
            baseline_median_hourly=baseline,
            congestion_ratio=cur_ratio,
            inbound_delay_rate_1h=ib_rate,
            delayed_inbound_count_1h=ib_delayed,
            total_inbound_count_1h=ib_total,
            active_tails_count=len(active_tails),
            hourly_profile=hourly_profile,
            departures=departures_summary[:18],
        )


@lru_cache(maxsize=32)
def _build_cached_graph(
    mode: DataSourceMode,
    hub_scope: str,
    clock_bucket_iso: str,
    ttl_bucket: int,
) -> InMemoryRotationGraph:
    del ttl_bucket
    source = get_data_source(mode)
    ref_dt = parse_iso_utc(clock_bucket_iso) if clock_bucket_iso else None
    batch = source.load_flights(hub_iata=hub_scope or None, reference_clock_utc=ref_dt)
    return InMemoryRotationGraph(batch=batch)


def get_rotation_graph(
    mode: DataSourceMode = "replay",
    hub_iata: str | None = None,
    clock_utc: str | None = None,
) -> InMemoryRotationGraph:
    ttl_bucket = int(time.time() // 120)
    if mode == "replay":
        source = get_data_source("replay")
        clock_str = clock_utc or source.current_clock.isoformat()  # type: ignore[attr-defined]
        return _build_cached_graph("replay", "", clock_str, ttl_bucket)
    hub_scope = (hub_iata or "MEX").upper().strip()
    clock_str = clock_utc or datetime.now(timezone.utc).replace(second=0, microsecond=0).isoformat()
    return _build_cached_graph("live", hub_scope, clock_str, ttl_bucket)
