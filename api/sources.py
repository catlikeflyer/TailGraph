"""
Unified `FlightDataSource` interface supporting:
1. Replay Mode (Default Offline Demo): Zero-cost bundled disruption-day dataset (`replay_disruption_day.json`)
   with causal clock projection so flights transition scheduled -> en_route -> landed.
2. Global Live Mode: TTL-cached adapter for AviationStack (`AVIATIONSTACK_API_KEY`) or
   FlightAware AeroAPI (`AEROAPI_KEY`) keyed by global airport IATA code (e.g., MEX, ICN, LHR, NRT, YYZ),
   normalizing live global schedules into the exact schema scored by our US BTS `model.txt`.
   Includes a graceful offline global-schedule fallback if no external API key is configured.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from functools import lru_cache
import json
import os
from pathlib import Path
import time
from typing import Protocol
import httpx

from api.schemas import FlightRecord, LegStatus

DATA_DIR = Path(__file__).resolve().parent / "data"
REPLAY_FILE = DATA_DIR / "replay_disruption_day.json"


def parse_iso_utc(ts: str) -> datetime:
    cleaned = ts.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class FlightDataBatch:
    def __init__(
        self,
        flights: list[FlightRecord],
        reference_clock_utc: datetime,
        provider_label: str,
        live_api_configured: bool,
        featured_tails: list[dict[str, str]] | None = None,
        supported_hubs: list[str] | None = None,
        min_clock_utc: str | None = None,
        max_clock_utc: str | None = None,
    ) -> None:
        self.flights = flights
        self.reference_clock_utc = reference_clock_utc
        self.provider_label = provider_label
        self.live_api_configured = live_api_configured
        self.featured_tails = featured_tails or []
        self.supported_hubs = supported_hubs or ["MEX", "ICN", "LHR", "NRT", "YYZ", "ORD", "ATL", "JFK", "LAX"]
        self.min_clock_utc = min_clock_utc or reference_clock_utc.isoformat()
        self.max_clock_utc = max_clock_utc or reference_clock_utc.isoformat()


class FlightDataSource(Protocol):
    def load_flights(
        self,
        hub_iata: str | None = None,
        reference_clock_utc: datetime | None = None,
    ) -> FlightDataBatch: ...


@lru_cache(maxsize=1)
def _load_raw_replay_json() -> dict[str, object]:
    return json.loads(REPLAY_FILE.read_text(encoding="utf-8"))


class ReplayFlightDataSource:
    """Zero-cost offline BTS-schema disruption day with causal time-stepping."""

    def __init__(self) -> None:
        raw = _load_raw_replay_json()
        self._default_clock = parse_iso_utc(str(raw["default_clock_utc"]))
        self._min_clock = parse_iso_utc(str(raw["min_clock_utc"]))
        self._max_clock = parse_iso_utc(str(raw["max_clock_utc"]))
        self._current_clock = self._default_clock

    @property
    def current_clock(self) -> datetime:
        return self._current_clock

    @property
    def min_clock(self) -> datetime:
        return self._min_clock

    @property
    def max_clock(self) -> datetime:
        return self._max_clock

    def step_clock(
        self,
        step_minutes: int = 90,
        current_clock_utc: str | None = None,
        set_clock_utc: str | None = None,
        reset: bool = False,
    ) -> tuple[datetime, datetime]:
        prev = parse_iso_utc(current_clock_utc) if current_clock_utc else self._current_clock
        if reset:
            nxt = self._default_clock
        elif set_clock_utc:
            nxt = parse_iso_utc(set_clock_utc)
        else:
            nxt = prev + timedelta(minutes=step_minutes)

        nxt = max(self._min_clock, min(self._max_clock, nxt))
        self._current_clock = nxt
        return prev, nxt

    def load_flights(
        self,
        hub_iata: str | None = None,
        reference_clock_utc: datetime | None = None,
    ) -> FlightDataBatch:
        raw = _load_raw_replay_json()
        clock = reference_clock_utc or self._current_clock
        clock = max(self._min_clock, min(self._max_clock, clock))

        projected: list[FlightRecord] = []
        raw_flights: list[dict[str, object]] = raw["flights"]  # type: ignore[assignment]

        for item in raw_flights:
            s_dep = parse_iso_utc(str(item["sched_dep_utc"]))
            s_arr = parse_iso_utc(str(item["sched_arr_utc"]))
            a_dep = parse_iso_utc(str(item["actual_dep_utc"]))
            a_arr = parse_iso_utc(str(item["actual_arr_utc"]))
            true_dep_del = float(item["dep_delay_min"])  # type: ignore[arg-type]
            true_arr_del = float(item["arr_delay_min"])  # type: ignore[arg-type]

            status: LegStatus
            obs_dep_utc: str | None = None
            obs_arr_utc: str | None = None
            obs_dep_del: float | None = None
            obs_arr_del: float | None = None

            if a_arr <= clock:
                status = "landed"
                obs_dep_utc = a_dep.isoformat()
                obs_arr_utc = a_arr.isoformat()
                obs_dep_del = true_dep_del
                obs_arr_del = true_arr_del
            elif a_dep <= clock < a_arr:
                status = "en_route"
                obs_dep_utc = a_dep.isoformat()
                obs_dep_del = true_dep_del
            else:
                status = "scheduled"
                # If scheduled departure has already passed without pushback, gate delay is observable!
                if clock > s_dep:
                    obs_dep_del = round((clock - s_dep).total_seconds() / 60.0, 1)

            projected.append(
                FlightRecord(
                    flight_id=str(item["flight_id"]),
                    fl_date=str(item["fl_date"]),
                    carrier=str(item["carrier"]),
                    tail_num=str(item["tail_num"]),
                    aircraft_type=str(item.get("aircraft_type", "B738")),
                    origin=str(item["origin"]),
                    dest=str(item["dest"]),
                    sched_dep_utc=s_dep.isoformat(),
                    sched_arr_utc=s_arr.isoformat(),
                    actual_dep_utc=obs_dep_utc,
                    actual_arr_utc=obs_arr_utc,
                    dep_delay_min=obs_dep_del,
                    arr_delay_min=obs_arr_del,
                    sched_block_min=float(item["sched_block_min"]),  # type: ignore[arg-type]
                    status=status,
                )
            )

        return FlightDataBatch(
            flights=projected,
            reference_clock_utc=clock,
            provider_label="Replay Mode (US BTS + Global Disruption Scenario)",
            live_api_configured=bool(os.getenv("AVIATIONSTACK_API_KEY") or os.getenv("AEROAPI_KEY")),
            featured_tails=raw.get("featured_tails", []),  # type: ignore[arg-type]
            supported_hubs=raw.get("supported_hubs", []),  # type: ignore[arg-type]
            min_clock_utc=self._min_clock.isoformat(),
            max_clock_utc=self._max_clock.isoformat(),
        )


def _normalize_aviationstack_items(items: list[dict[str, object]]) -> list[FlightRecord]:
    """Normalize AviationStack `/v1/flights` payloads into unified FlightRecord objects."""
    records: list[FlightRecord] = []
    seen_keys: set[tuple[str, str]] = set()

    for idx, entry in enumerate(items):
        dep = entry.get("departure") or {}
        arr = entry.get("arrival") or {}
        fl_info = entry.get("flight") or {}
        airline = entry.get("airline") or {}
        aircraft = entry.get("aircraft") or {}

        if not isinstance(dep, dict) or not isinstance(arr, dict):
            continue

        orig = str(dep.get("iata") or "").upper().strip()
        dest = str(arr.get("iata") or "").upper().strip()
        s_dep_raw = dep.get("scheduled")
        s_arr_raw = arr.get("scheduled")
        if not orig or not dest or not s_dep_raw or not s_arr_raw:
            continue

        s_dep = parse_iso_utc(str(s_dep_raw))
        s_arr = parse_iso_utc(str(s_arr_raw))
        block_min = max(25.0, (s_arr - s_dep).total_seconds() / 60.0)

        carrier = str((airline.get("iata") if isinstance(airline, dict) else None) or "XX").upper()
        fl_iata = str((fl_info.get("iata") if isinstance(fl_info, dict) else None) or f"{carrier}{100 + idx}").upper()
        dedup_key = (fl_iata, s_dep.isoformat())
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        reg = str((aircraft.get("registration") if isinstance(aircraft, dict) else None) or "").upper().strip()
        ac_type = str((aircraft.get("iata") if isinstance(aircraft, dict) else None) or "A320").upper()
        if not reg:
            # Deterministic aircraft pairing fallback when free tier omits registration
            slot_bucket = (hash(f"{carrier}-{ac_type}") % 12) + 10
            reg = f"{carrier}-T{slot_bucket}"

        raw_status = str(entry.get("flight_status") or "scheduled").lower()
        status: LegStatus = (
            "landed" if raw_status == "landed" else "en_route" if raw_status == "active" else "scheduled"
        )

        dep_delay = dep.get("delay")
        arr_delay = arr.get("delay")
        dep_del_f = float(dep_delay) if dep_delay is not None else None
        arr_del_f = float(arr_delay) if arr_delay is not None else None

        a_dep_raw = dep.get("actual") or dep.get("estimated")
        a_arr_raw = arr.get("actual") or arr.get("estimated")
        a_dep_iso = parse_iso_utc(str(a_dep_raw)).isoformat() if a_dep_raw else None
        a_arr_iso = parse_iso_utc(str(a_arr_raw)).isoformat() if a_arr_raw else None

        if dep_del_f is None and a_dep_iso is not None:
            dep_del_f = round((parse_iso_utc(a_dep_iso) - s_dep).total_seconds() / 60.0, 1)
        if arr_del_f is None and a_arr_iso is not None and status == "landed":
            arr_del_f = round((parse_iso_utc(a_arr_iso) - s_arr).total_seconds() / 60.0, 1)

        records.append(
            FlightRecord(
                flight_id=fl_iata,
                fl_date=s_dep.strftime("%Y-%m-%d"),
                carrier=carrier,
                tail_num=reg,
                aircraft_type=ac_type,
                origin=orig,
                dest=dest,
                sched_dep_utc=s_dep.isoformat(),
                sched_arr_utc=s_arr.isoformat(),
                actual_dep_utc=a_dep_iso,
                actual_arr_utc=a_arr_iso if status == "landed" else None,
                dep_delay_min=dep_del_f,
                arr_delay_min=arr_del_f if status == "landed" else None,
                sched_block_min=round(block_min, 1),
                status=status,
            )
        )
    return records


def _normalize_aeroapi_payload(payload: dict[str, object]) -> list[FlightRecord]:
    """Normalize FlightAware AeroAPI `/airports/{id}/flights` into unified FlightRecord objects."""
    records: list[FlightRecord] = []
    seen_keys: set[tuple[str, str]] = set()

    buckets: list[dict[str, object]] = []
    for section in ("arrivals", "departures", "scheduled_arrivals", "scheduled_departures"):
        sec_items = payload.get(section)
        if isinstance(sec_items, list):
            buckets.extend(sec_items)

    for idx, entry in enumerate(buckets):
        orig_obj = entry.get("origin") or {}
        dest_obj = entry.get("destination") or {}
        if not isinstance(orig_obj, dict) or not isinstance(dest_obj, dict):
            continue

        orig = str(orig_obj.get("code_iata") or orig_obj.get("code") or "").upper().strip()
        dest = str(dest_obj.get("code_iata") or dest_obj.get("code") or "").upper().strip()
        s_dep_raw = entry.get("scheduled_out") or entry.get("scheduled_off")
        s_arr_raw = entry.get("scheduled_in") or entry.get("scheduled_on")
        if not orig or not dest or not s_dep_raw or not s_arr_raw:
            continue

        s_dep = parse_iso_utc(str(s_dep_raw))
        s_arr = parse_iso_utc(str(s_arr_raw))
        block_min = max(25.0, (s_arr - s_dep).total_seconds() / 60.0)

        ident = str(entry.get("ident_iata") or entry.get("ident") or f"FL{100 + idx}").upper()
        dedup_key = (ident, s_dep.isoformat())
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        carrier = str(entry.get("operator_iata") or ident[:2] or "XX").upper()
        reg = str(entry.get("registration") or f"{carrier}-R{(idx % 10) + 10}").upper()
        ac_type = str(entry.get("aircraft_type") or "B738").upper()

        a_dep_raw = entry.get("actual_out") or entry.get("actual_off")
        a_arr_raw = entry.get("actual_in") or entry.get("actual_on")
        a_dep_iso = parse_iso_utc(str(a_dep_raw)).isoformat() if a_dep_raw else None
        a_arr_iso = parse_iso_utc(str(a_arr_raw)).isoformat() if a_arr_raw else None

        status: LegStatus = "landed" if a_arr_iso else "en_route" if a_dep_iso else "scheduled"
        dep_del_s = entry.get("departure_delay")
        arr_del_s = entry.get("arrival_delay")
        dep_del_f = round(float(dep_del_s) / 60.0, 1) if dep_del_s is not None else None
        arr_del_f = round(float(arr_del_s) / 60.0, 1) if (arr_del_s is not None and status == "landed") else None

        records.append(
            FlightRecord(
                flight_id=ident,
                fl_date=s_dep.strftime("%Y-%m-%d"),
                carrier=carrier,
                tail_num=reg,
                aircraft_type=ac_type,
                origin=orig,
                dest=dest,
                sched_dep_utc=s_dep.isoformat(),
                sched_arr_utc=s_arr.isoformat(),
                actual_dep_utc=a_dep_iso,
                actual_arr_utc=a_arr_iso,
                dep_delay_min=dep_del_f,
                arr_delay_min=arr_del_f,
                sched_block_min=round(block_min, 1),
                status=status,
            )
        )
    return records


@lru_cache(maxsize=64)
def _cached_aviationstack_fetch(hub_iata: str, ttl_slot: int, api_key: str) -> list[FlightRecord]:
    del ttl_slot  # Used for 5-minute cache bucket invalidation
    base_url = os.getenv("AVIATIONSTACK_BASE_URL", "http://api.aviationstack.com/v1/flights")
    combined: list[dict[str, object]] = []
    with httpx.Client(timeout=10.0) as client:
        for param_key in ("dep_iata", "arr_iata"):
            resp = client.get(
                base_url,
                params={"access_key": api_key, param_key: hub_iata.upper(), "limit": 100},
            )
            resp.raise_for_status()
            body = resp.json()
            data = body.get("data")
            if isinstance(data, list):
                combined.extend(data)
    return _normalize_aviationstack_items(combined)


@lru_cache(maxsize=64)
def _cached_aeroapi_fetch(hub_iata: str, ttl_slot: int, api_key: str) -> list[FlightRecord]:
    del ttl_slot
    url = f"https://aeroapi.flightaware.com/aeroapi/airports/{hub_iata.upper()}/flights"
    with httpx.Client(timeout=10.0) as client:
        resp = client.get(url, headers={"x-apikey": api_key}, params={"max_pages": 2})
        resp.raise_for_status()
        payload = resp.json()
    return _normalize_aeroapi_payload(payload)


class GlobalLiveFlightDataSource:
    """
    Global Live adapter keyed by IATA hub code (MEX, ICN, LHR, NRT, YYZ, etc.).
    Uses 5-minute TTL caching to protect external rate limits.
    When neither AVIATIONSTACK_API_KEY nor AEROAPI_KEY is configured, gracefully serves
    the global schedule mirror labeled transparently so live-mode hub/tail scoring can be
    inspected without paid keys.
    """

    def __init__(self, replay_fallback: ReplayFlightDataSource) -> None:
        self._replay_fallback = replay_fallback

    def load_flights(
        self,
        hub_iata: str | None = None,
        reference_clock_utc: datetime | None = None,
    ) -> FlightDataBatch:
        aero_key = os.getenv("AEROAPI_KEY", "").strip()
        avstack_key = os.getenv("AVIATIONSTACK_API_KEY", "").strip()
        target_hub = (hub_iata or "MEX").upper().strip()
        ttl_slot = int(time.time() // 300)  # 5-minute TTL cache bucket
        now_utc = reference_clock_utc or datetime.now(timezone.utc)

        if aero_key:
            flights = _cached_aeroapi_fetch(target_hub, ttl_slot, aero_key)
            return FlightDataBatch(
                flights=flights,
                reference_clock_utc=now_utc,
                provider_label=f"FlightAware AeroAPI Live ({target_hub})",
                live_api_configured=True,
                supported_hubs=["MEX", "ICN", "LHR", "NRT", "YYZ", "ORD", "ATL", "JFK", "LAX"],
            )

        if avstack_key:
            flights = _cached_aviationstack_fetch(target_hub, ttl_slot, avstack_key)
            return FlightDataBatch(
                flights=flights,
                reference_clock_utc=now_utc,
                provider_label=f"AviationStack Global Live ({target_hub})",
                live_api_configured=True,
                supported_hubs=["MEX", "ICN", "LHR", "NRT", "YYZ", "ORD", "ATL", "JFK", "LAX"],
            )

        # Graceful zero-key global live mirror using global hubs (MEX, ICN, LHR, NRT, YYZ)
        fallback_batch = self._replay_fallback.load_flights(
            hub_iata=target_hub,
            reference_clock_utc=reference_clock_utc,
        )
        return FlightDataBatch(
            flights=fallback_batch.flights,
            reference_clock_utc=fallback_batch.reference_clock_utc,
            provider_label="Global Hub Mirror (Set AVIATIONSTACK_API_KEY or AEROAPI_KEY for live telemetry)",
            live_api_configured=False,
            featured_tails=fallback_batch.featured_tails,
            supported_hubs=fallback_batch.supported_hubs,
            min_clock_utc=fallback_batch.min_clock_utc,
            max_clock_utc=fallback_batch.max_clock_utc,
        )


REPLAY_SOURCE = ReplayFlightDataSource()
LIVE_SOURCE = GlobalLiveFlightDataSource(REPLAY_SOURCE)


def get_data_source(mode: str = "replay") -> FlightDataSource:
    if mode == "live":
        return LIVE_SOURCE
    return REPLAY_SOURCE
