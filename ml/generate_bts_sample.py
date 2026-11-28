"""
Generate realistic US BTS On-Time Performance CSVs for offline training (`ml/data/bts_ontime_sample.csv`)
and a multi-hub global + US disruption-day replay dataset (`api/data/replay_disruption_day.json`)
matching the BTS schema for zero-cost offline Replay Mode.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
BTS_CSV_PATH = ROOT_DIR / "ml" / "data" / "bts_ontime_sample.csv"
REPLAY_JSON_PATH = ROOT_DIR / "api" / "data" / "replay_disruption_day.json"

US_HUBS = [
    ("ATL", 42),
    ("ORD", 38),
    ("DFW", 36),
    ("DEN", 34),
    ("LAX", 30),
    ("JFK", 28),
    ("SFO", 24),
    ("SEA", 22),
    ("CLT", 24),
    ("MIA", 22),
    ("BOS", 20),
    ("PHX", 20),
    ("IAH", 24),
    ("MSP", 18),
    ("DTW", 18),
    ("EWR", 24),
]

CARRIERS = ["AA", "DL", "UA", "WN", "AS", "B6"]


def _hhmm_from_dt(dt: datetime) -> str:
    return f"{dt.hour:02d}{dt.minute:02d}"


def generate_bts_training_csv(out_path: Path = BTS_CSV_PATH, n_days: int = 18, n_tails: int = 340, seed: int = 42) -> Path:
    """
    Simulate realistic US BTS On-Time Reporting rows with physical aircraft rotations,
    hub congestion banks, weather/ATC inbound cascades, and turnaround slack absorption.
    """
    rng = np.random.default_rng(seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    hub_codes = [h[0] for h in US_HUBS]
    hub_weights = np.array([h[1] for h in US_HUBS], dtype=float)
    hub_weights /= hub_weights.sum()

    # Block time lookup (symmetric + slight directional wind)
    block_lookup: dict[tuple[str, str], int] = {}
    for i, a in enumerate(hub_codes):
        for j, b in enumerate(hub_codes):
            if a == b:
                continue
            base = 65 + int(abs(i - j) * 14 + ((i * 7 + j * 13) % 55))
            wind = 8 if i < j else -5
            block_lookup[(a, b)] = max(50, min(330, base + wind))

    base_date = datetime(2026, 7, 6, tzinfo=timezone.utc)  # Monday
    tails = [f"N{100 + idx:03d}{CARRIERS[idx % len(CARRIERS)][0]}G" for idx in range(n_tails)]
    tail_carrier = {t: CARRIERS[idx % len(CARRIERS)] for idx, t in enumerate(tails)}

    rows: list[dict[str, object]] = []

    for day_idx in range(n_days):
        day_dt = base_date + timedelta(days=day_idx)
        fl_date = day_dt.strftime("%Y-%m-%d")
        dow = day_dt.isoweekday()

        # Select 2-3 weather-disrupted hubs per day with peak storm window
        disrupted_hubs: dict[str, tuple[int, int, float]] = {}
        n_storms = int(rng.integers(2, 5))
        storm_choices = rng.choice(hub_codes, size=n_storms, replace=False)
        for sh in storm_choices:
            start_hr = int(rng.integers(9, 17))
            end_hr = min(23, start_hr + int(rng.integers(3, 7)))
            severity = float(rng.uniform(14.0, 38.0))
            disrupted_hubs[str(sh)] = (start_hr, end_hr, severity)

        # Hourly bank multiplier curve (peaks 07-09, 12-14, 17-20)
        hour_bank = {
            h: (
                1.45 if h in (7, 8, 17, 18, 19)
                else 1.20 if h in (9, 12, 13, 16, 20)
                else 0.85 if h in (6, 10, 11, 14, 15, 21)
                else 0.50
            )
            for h in range(24)
        }

        for t_idx, tail in enumerate(tails):
            carrier = tail_carrier[tail]
            n_legs = int(rng.choice([3, 4, 5, 6], p=[0.20, 0.42, 0.28, 0.10]))
            cur_origin = str(rng.choice(hub_codes, p=hub_weights))

            # First departure between 05:15 and 08:45
            first_dep_min = int(rng.integers(5 * 60 + 15, 8 * 60 + 45))
            sched_dep_dt = day_dt + timedelta(minutes=first_dep_min)

            prev_actual_arr_delay = 0.0
            prev_sched_arr_dt: datetime | None = None

            for leg_idx in range(1, n_legs + 1):
                # Pick destination != cur_origin
                dest_probs = np.array([w if c != cur_origin else 0.0 for c, w in zip(hub_codes, hub_weights)])
                dest_probs /= dest_probs.sum()
                dest = str(rng.choice(hub_codes, p=dest_probs))

                if prev_sched_arr_dt is not None:
                    # Scheduled turnaround slack between 32 and 115 minutes
                    slack_min = int(rng.choice(
                        [34, 40, 45, 52, 60, 72, 90, 115],
                        p=[0.10, 0.18, 0.22, 0.18, 0.14, 0.09, 0.06, 0.03],
                    ))
                    sched_dep_dt = prev_sched_arr_dt + timedelta(minutes=slack_min)

                # Stop rotation if scheduled departure crosses midnight + 1h
                if (sched_dep_dt - day_dt).total_seconds() / 60.0 > 23 * 60 + 30:
                    break

                sched_block = block_lookup[(cur_origin, dest)]
                sched_arr_dt = sched_dep_dt + timedelta(minutes=sched_block)

                dep_hr = sched_dep_dt.hour
                arr_hr = sched_arr_dt.hour

                # Propagated turnaround delay: max(0, prev_arr_delay - (turnaround_slack - min_turn_time))
                min_turn_time = 28.0
                if prev_sched_arr_dt is not None:
                    turn_slack = (sched_dep_dt - prev_sched_arr_dt).total_seconds() / 60.0
                    unabsorbed_delay = max(0.0, prev_actual_arr_delay - max(0.0, turn_slack - min_turn_time))
                else:
                    turn_slack = 180.0
                    unabsorbed_delay = 0.0

                # Origin disruption / congestion shock
                origin_shock = 0.0
                if cur_origin in disrupted_hubs:
                    s_hr, e_hr, sev = disrupted_hubs[cur_origin]
                    if s_hr <= dep_hr <= e_hr:
                        origin_shock = float(rng.gamma(shape=2.0, scale=sev / 2.0))
                    elif e_hr < dep_hr <= e_hr + 2:
                        origin_shock = float(rng.gamma(shape=1.3, scale=sev / 3.5))

                dest_shock = 0.0
                if dest in disrupted_hubs:
                    s_hr, e_hr, sev = disrupted_hubs[dest]
                    if s_hr <= arr_hr <= e_hr:
                        dest_shock = float(rng.gamma(shape=1.6, scale=sev / 2.8))

                # Congestion + time-of-day + weekend/weekday baseline noise
                cong_component = (hour_bank.get(dep_hr, 0.8) - 0.85) * 9.5 + (hour_bank.get(arr_hr, 0.8) - 0.85) * 6.5
                dow_component = 2.5 if dow in (1, 5, 7) else 0.0
                ops_noise = float(rng.normal(loc=-2.5, scale=7.5))
                rare_mech = float(rng.exponential(scale=26.0)) if rng.random() < 0.035 else 0.0

                dep_delay = max(-12.0, round(unabsorbed_delay * 0.94 + origin_shock + max(0.0, cong_component) + dow_component + rare_mech + rng.normal(0.0, 4.5), 1))
                airborne_delta = round(dest_shock + ops_noise - 0.03 * max(0, sched_block - 90), 1)
                arr_delay = max(-25.0, round(dep_delay + airborne_delta, 1))

                actual_dep_dt = sched_dep_dt + timedelta(minutes=dep_delay)
                actual_arr_dt = sched_arr_dt + timedelta(minutes=arr_delay)

                fl_num = 100 + ((t_idx * 17 + leg_idx * 31 + day_idx * 7) % 8800)

                rows.append(
                    {
                        "FL_DATE": fl_date,
                        "OP_UNIQUE_CARRIER": carrier,
                        "TAIL_NUM": tail,
                        "OP_CARRIER_FL_NUM": fl_num,
                        "ORIGIN": cur_origin,
                        "DEST": dest,
                        "CRS_DEP_TIME": _hhmm_from_dt(sched_dep_dt),
                        "DEP_TIME": _hhmm_from_dt(actual_dep_dt),
                        "DEP_DELAY": dep_delay,
                        "CRS_ARR_TIME": _hhmm_from_dt(sched_arr_dt),
                        "ARR_TIME": _hhmm_from_dt(actual_arr_dt),
                        "ARR_DELAY": arr_delay,
                        "CRS_ELAPSED_TIME": sched_block,
                        "SCHED_DEP_UTC": sched_dep_dt.isoformat(),
                        "SCHED_ARR_UTC": sched_arr_dt.isoformat(),
                        "CANCELLED": 0,
                        "DIVERTED": 0,
                    }
                )

                prev_actual_arr_delay = arr_delay
                prev_sched_arr_dt = sched_arr_dt
                cur_origin = dest

    fieldnames = [
        "FL_DATE",
        "OP_UNIQUE_CARRIER",
        "TAIL_NUM",
        "OP_CARRIER_FL_NUM",
        "ORIGIN",
        "DEST",
        "CRS_DEP_TIME",
        "DEP_TIME",
        "DEP_DELAY",
        "CRS_ARR_TIME",
        "ARR_TIME",
        "ARR_DELAY",
        "CRS_ELAPSED_TIME",
        "SCHED_DEP_UTC",
        "SCHED_ARR_UTC",
        "CANCELLED",
        "DIVERTED",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return out_path


def generate_replay_disruption_json(out_path: Path = REPLAY_JSON_PATH, seed: int = 108) -> Path:
    """
    Generate a rich, realistic disruption-day dataset (`api/data/replay_disruption_day.json`)
    covering both US BTS hubs (`ORD`, `JFK`, `LAX`, `ATL`) and global transfer hubs
    (`MEX`, `ICN`, `LHR`, `NRT`, `YYZ`) with featured hero aircraft rotations and background
    hub bank traffic so 1-hour congestion and inbound delay cascades behave realistically.
    """
    rng = np.random.default_rng(seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    day_dt = datetime(2026, 11, 27, 0, 0, tzinfo=timezone.utc)  # Friday disruption day
    fl_date = "2026-11-27"

    # Featured showcase aircraft chains across Global & US hubs
    featured_rotations = [
        {
            "tail_num": "N841TG",
            "carrier": "UA",
            "aircraft_type": "B737-900ER",
            "headline": "ORD Thunderstorms -> Tight Turn Cascade",
            "legs": [
                ("UA412", "BOS", "ORD", "06:10", 150, 38.0, 44.0),
                ("UA1189", "ORD", "DEN", "09:22", 155, 41.0, 49.0),
                ("UA1744", "DEN", "SFO", "12:38", 160, 39.0, 43.0),
                ("UA2091", "SFO", "LAX", "15:55", 85, 29.0, 31.0),
                ("UA2418", "LAX", "ORD", "18:05", 240, 22.0, 26.0),
            ],
        },
        {
            "tail_num": "XA-AMX",
            "carrier": "AM",
            "aircraft_type": "B737-MAX8",
            "headline": "MEX Morning Fog Bank -> North America Rotation",
            "legs": [
                ("AM402", "GDL", "MEX", "06:30", 75, 42.0, 51.0),
                ("AM680", "MEX", "YYZ", "08:30", 285, 46.0, 54.0),
                ("AM681", "YYZ", "MEX", "14:05", 295, 38.0, 42.0),
                ("AM428", "MEX", "CUN", "19:45", 135, 29.0, 33.0),
            ],
        },
        {
            "tail_num": "HL7644",
            "carrier": "KE",
            "aircraft_type": "A330-300",
            "headline": "ICN Crosswind Flow Control -> East Asia Shuttle",
            "legs": [
                ("KE701", "ICN", "NRT", "05:40", 145, 28.0, 36.0),
                ("KE702", "NRT", "ICN", "08:50", 155, 34.0, 41.0),
                ("KE123", "ICN", "PUS", "12:10", 65, 29.0, 32.0),
                ("KE128", "PUS", "ICN", "14:00", 70, 22.0, 25.0),
                ("KE719", "ICN", "NRT", "16:05", 145, 14.0, 18.0),
            ],
        },
        {
            "tail_num": "G-XWBA",
            "carrier": "BA",
            "aircraft_type": "A321neo",
            "headline": "LHR Holding Stacks -> European Short-Haul Chain",
            "legs": [
                ("BA304", "CDG", "LHR", "06:45", 75, 35.0, 47.0),
                ("BA906", "LHR", "FRA", "08:40", 95, 44.0, 50.0),
                ("BA907", "FRA", "LHR", "11:00", 100, 38.0, 46.0),
                ("BA460", "LHR", "MAD", "13:30", 145, 31.0, 34.0),
                ("BA461", "MAD", "LHR", "16:50", 145, 18.0, 21.0),
            ],
        },
        {
            "tail_num": "JA891A",
            "carrier": "NH",
            "aircraft_type": "B787-8",
            "headline": "NRT Buffer Recovery Showcase (Ample Turnaround Slack)",
            "legs": [
                ("NH214", "CTS", "NRT", "06:00", 105, 32.0, 35.0),
                ("NH807", "NRT", "ICN", "09:15", 160, 6.0, 8.0),
                ("NH808", "ICN", "NRT", "13:10", 150, 9.0, 11.0),
                ("NH215", "NRT", "ITM", "17:00", 80, 0.0, -2.0),
            ],
        },
        {
            "tail_num": "C-FITU",
            "carrier": "AC",
            "aircraft_type": "A220-300",
            "headline": "YYZ De-Icing Queue -> Transborder Tight Turns",
            "legs": [
                ("AC401", "YUL", "YYZ", "06:20", 80, 26.0, 34.0),
                ("AC742", "YYZ", "LGA", "08:20", 90, 32.0, 44.0),
                ("AC747", "LGA", "YYZ", "10:35", 95, 39.0, 48.0),
                ("AC503", "YYZ", "ORD", "12:55", 110, 42.0, 52.0),
                ("AC508", "ORD", "YYZ", "15:30", 105, 44.0, 49.0),
            ],
        },
        {
            "tail_num": "N509TG",
            "carrier": "DL",
            "aircraft_type": "A321-200",
            "headline": "ATL Clean Morning -> Afternoon Storm Buildup",
            "legs": [
                ("DL881", "MIA", "ATL", "06:15", 115, -3.0, -5.0),
                ("DL1042", "ATL", "JFK", "09:05", 140, 2.0, 6.0),
                ("DL1429", "JFK", "ATL", "12:20", 150, 19.0, 28.0),
                ("DL1903", "ATL", "LAX", "15:35", 280, 24.0, 31.0),
            ],
        },
    ]

    flights: list[dict[str, object]] = []

    for rot in featured_rotations:
        tail = str(rot["tail_num"])
        carrier = str(rot["carrier"])
        ac_type = str(rot["aircraft_type"])
        for fl_id, orig, dst, dep_hm, block_min, dep_del, arr_del in rot["legs"]:
            hr, mn = map(int, dep_hm.split(":"))
            s_dep = day_dt.replace(hour=hr, minute=mn)
            s_arr = s_dep + timedelta(minutes=int(block_min))
            a_dep = s_dep + timedelta(minutes=float(dep_del))
            a_arr = s_arr + timedelta(minutes=float(arr_del))
            flights.append(
                {
                    "flight_id": fl_id,
                    "fl_date": fl_date,
                    "carrier": carrier,
                    "tail_num": tail,
                    "aircraft_type": ac_type,
                    "origin": orig,
                    "dest": dst,
                    "sched_dep_utc": s_dep.isoformat(),
                    "sched_arr_utc": s_arr.isoformat(),
                    "actual_dep_utc": a_dep.isoformat(),
                    "actual_arr_utc": a_arr.isoformat(),
                    "dep_delay_min": float(dep_del),
                    "arr_delay_min": float(arr_del),
                    "sched_block_min": int(block_min),
                }
            )

    # Add realistic background bank traffic across MEX, ICN, LHR, NRT, YYZ, ORD, ATL, JFK, LAX
    hub_networks = {
        "MEX": (["GDL", "MTY", "CUN", "TIJ", "LAX", "IAH", "BOG"], "AM", "XA-", (7, 11, 28.0)),
        "ICN": (["NRT", "PUS", "CJU", "HKG", "TPE", "SIN", "BKK"], "KE", "HL", (7, 13, 24.0)),
        "LHR": (["CDG", "FRA", "AMS", "MAD", "DUB", "EDI", "ZRH"], "BA", "G-TT", (8, 14, 30.0)),
        "NRT": (["ICN", "CTS", "ITM", "FUK", "OKA", "TPE", "MNL"], "NH", "JA", (14, 18, 15.0)),
        "YYZ": (["YUL", "YVR", "YYC", "LGA", "ORD", "BOS", "YOW"], "AC", "C-G", (8, 15, 26.0)),
        "ORD": (["DEN", "JFK", "LAX", "BOS", "MSP", "DTW", "DFW"], "UA", "N7", (8, 16, 32.0)),
        "ATL": (["MIA", "JFK", "CLT", "DFW", "MCO", "TPA", "BOS"], "DL", "N3", (13, 19, 24.0)),
        "JFK": (["BOS", "LAX", "SFO", "MIA", "ORD", "ATL", "CLT"], "B6", "N6", (11, 17, 22.0)),
        "LAX": (["SFO", "SEA", "PHX", "DEN", "ORD", "LAS", "JFK"], "WN", "N8", (15, 20, 18.0)),
    }

    bg_counter = 3000
    for hub, (spokes, carrier, prefix, (d_start, d_end, d_sev)) in hub_networks.items():
        for idx in range(18):
            tail = f"{prefix}{10 + idx:02d}{hub[0]}"
            spoke = spokes[idx % len(spokes)]
            start_min = int(rng.integers(5 * 60, 8 * 60 + 30))
            cur_orig = spoke if idx % 2 == 0 else hub
            cur_dest = hub if cur_orig != hub else spoke
            s_dep = day_dt + timedelta(minutes=start_min)
            prev_arr_del = 0.0

            for leg_i in range(4):
                bg_counter += 1
                block_m = int(rng.integers(75, 165))
                s_arr = s_dep + timedelta(minutes=block_m)
                if (s_dep - day_dt).total_seconds() > 22.5 * 3600:
                    break

                hr = s_dep.hour
                in_storm = (cur_orig == hub or cur_dest == hub) and (d_start <= hr <= d_end)
                shock = float(rng.gamma(2.0, d_sev / 2.2)) if in_storm else float(rng.normal(2.0, 5.0))
                dep_del = round(max(-8.0, max(0.0, prev_arr_del - 18.0) * 0.85 + max(-5.0, shock)), 1)
                arr_del = round(max(-15.0, dep_del + float(rng.normal(-1.5, 5.5))), 1)

                flights.append(
                    {
                        "flight_id": f"{carrier}{bg_counter}",
                        "fl_date": fl_date,
                        "carrier": carrier,
                        "tail_num": tail,
                        "aircraft_type": "A320neo",
                        "origin": cur_orig,
                        "dest": cur_dest,
                        "sched_dep_utc": s_dep.isoformat(),
                        "sched_arr_utc": s_arr.isoformat(),
                        "actual_dep_utc": (s_dep + timedelta(minutes=dep_del)).isoformat(),
                        "actual_arr_utc": (s_arr + timedelta(minutes=arr_del)).isoformat(),
                        "dep_delay_min": dep_del,
                        "arr_delay_min": arr_del,
                        "sched_block_min": block_m,
                    }
                )
                prev_arr_del = arr_del
                slack = int(rng.choice([38, 45, 55, 70]))
                s_dep = s_arr + timedelta(minutes=slack)
                next_spoke = spokes[(idx + leg_i + 1) % len(spokes)]
                cur_orig, cur_dest = cur_dest, (hub if cur_dest != hub else next_spoke)

    payload = {
        "scenario_date": fl_date,
        "default_clock_utc": "2026-11-27T11:30:00+00:00",
        "min_clock_utc": "2026-11-27T06:30:00+00:00",
        "max_clock_utc": "2026-11-27T22:30:00+00:00",
        "featured_tails": [
            {
                "tail_num": r["tail_num"],
                "carrier": r["carrier"],
                "aircraft_type": r["aircraft_type"],
                "headline": r["headline"],
                "primary_hub": r["legs"][0][2] if r["legs"][0][1] not in hub_networks else r["legs"][0][1],
            }
            for r in featured_rotations
        ],
        "supported_hubs": ["ORD", "MEX", "ICN", "LHR", "NRT", "YYZ", "ATL", "JFK", "LAX"],
        "flights": flights,
    }

    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


if __name__ == "__main__":
    csv_file = generate_bts_training_csv()
    replay_file = generate_replay_disruption_json()
    print(f"Generated BTS sample CSV: {csv_file}")
    print(f"Generated Replay disruption JSON: {replay_file}")
