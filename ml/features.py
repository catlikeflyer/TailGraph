"""
DuckDB + Parquet route-agnostic feature engineering pipeline for US BTS On-Time Performance data.

Strict Transferability Constraint:
- NEVER expose ORIGIN, DEST, OP_UNIQUE_CARRIER, or TAIL_NUM as model features.
- Engineer only scale-invariant, route-agnostic aircraft rotation & hub congestion features
  so the trained LightGBM artifacts transfer zero-shot to global hubs (MEX, ICN, LHR, NRT, YYZ).
"""

from __future__ import annotations

from pathlib import Path
import duckdb
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CSV = ROOT_DIR / "ml" / "data" / "bts_ontime_sample.csv"
RAW_PARQUET = ROOT_DIR / "ml" / "data" / "bts_flights.parquet"
FEATURES_PARQUET = ROOT_DIR / "ml" / "data" / "bts_features.parquet"

FEATURE_NAMES: list[str] = [
    "prev_leg_arr_delay_min",
    "turnaround_slack_min",
    "effective_slack_min",
    "leg_number_of_day",
    "origin_inbound_delay_rate_1h",
    "origin_congestion_ratio",
    "dest_congestion_ratio",
    "sched_block_min",
    "hour_of_day",
    "day_of_week",
]

FORBIDDEN_IDENTIFIERS: set[str] = {
    "ORIGIN",
    "DEST",
    "OP_UNIQUE_CARRIER",
    "CARRIER",
    "TAIL_NUM",
    "OP_CARRIER_FL_NUM",
    "FLIGHT_ID",
    "origin",
    "dest",
    "carrier",
    "tail_num",
    "flight_id",
}


def assert_transferable_features(columns: list[str]) -> None:
    leaked = FORBIDDEN_IDENTIFIERS.intersection(columns)
    if leaked:
        raise ValueError(f"Transferability violation! Route/carrier identifiers in features: {sorted(leaked)}")


def _resolve_col(col_lookup: dict[str, str], candidates: tuple[str, ...]) -> str:
    for cand in candidates:
        if cand.upper() in col_lookup:
            return f'"{col_lookup[cand.upper()]}"'
    raise ValueError(f"Could not find any of expected BTS columns {candidates} in CSV header.")


def ingest_csv_to_parquet(
    csv_glob: str | Path = DEFAULT_CSV,
    parquet_out: Path = RAW_PARQUET,
) -> Path:
    """
    Ingest US BTS On-Time Performance CSV(s) into normalized Parquet via DuckDB.
    Automatically supports:
      1. BTS PREZIP CamelCase CSVs (`FlightDate`, `Reporting_Airline`, `Tail_Number`, `CRSDepTime`, ...)
      2. BTS DL_SelectFields UPPER_SNAKE CSVs (`FL_DATE`, `OP_UNIQUE_CARRIER`, `TAIL_NUM`, `CRS_DEP_TIME`, ...)
      3. Pre-enriched sample CSVs containing `SCHED_DEP_UTC` / `SCHED_ARR_UTC`.
    """
    parquet_out.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(":memory:")

    csv_path_str = str(csv_glob).replace("'", "''")
    cols_df = con.execute(
        f"DESCRIBE SELECT * FROM read_csv_auto('{csv_path_str}', header=true, union_by_name=true, ignore_errors=true, sample_size=20000)"
    ).df()
    col_lookup: dict[str, str] = {str(c).upper(): str(c) for c in cols_df["column_name"].tolist()}

    c_date = _resolve_col(col_lookup, ("FL_DATE", "FlightDate"))
    c_carrier = _resolve_col(col_lookup, ("OP_UNIQUE_CARRIER", "Reporting_Airline", "IATA_CODE_Reporting_Airline"))
    c_tail = _resolve_col(col_lookup, ("TAIL_NUM", "Tail_Number"))
    c_flnum = _resolve_col(col_lookup, ("OP_CARRIER_FL_NUM", "Flight_Number_Reporting_Airline"))
    c_origin = _resolve_col(col_lookup, ("ORIGIN", "Origin"))
    c_dest = _resolve_col(col_lookup, ("DEST", "Dest"))
    c_dep_delay = _resolve_col(col_lookup, ("DEP_DELAY", "DepDelay"))
    c_arr_delay = _resolve_col(col_lookup, ("ARR_DELAY", "ArrDelay"))
    c_block = _resolve_col(col_lookup, ("CRS_ELAPSED_TIME", "CRSElapsedTime"))
    c_cancelled = _resolve_col(col_lookup, ("CANCELLED", "Cancelled"))
    c_diverted = _resolve_col(col_lookup, ("DIVERTED", "Diverted"))

    has_iso_ts = "SCHED_DEP_UTC" in col_lookup and "SCHED_ARR_UTC" in col_lookup

    tz_join_sql = ""
    if has_iso_ts:
        c_sdep_utc = _resolve_col(col_lookup, ("SCHED_DEP_UTC",))
        c_sarr_utc = _resolve_col(col_lookup, ("SCHED_ARR_UTC",))
        ts_expr = f"""
            CAST(src.{c_sdep_utc} AS TIMESTAMPTZ) AS sched_dep_ts,
            CAST(src.{c_sarr_utc} AS TIMESTAMPTZ) AS sched_arr_ts,
        """
    else:
        c_crs_dep = _resolve_col(col_lookup, ("CRS_DEP_TIME", "CRSDepTime"))
        dep_hhmm = f"TRY_CAST(src.{c_crs_dep} AS INTEGER)"
        block_int = f"CAST(ROUND(TRY_CAST(src.{c_block} AS DOUBLE)) AS INTEGER)"
        naive_dep_expr = f"""
            (
                CAST(src.{c_date} AS TIMESTAMP)
                + INTERVAL 1 HOUR * CAST(FLOOR({dep_hhmm} / 100) AS INTEGER)
                + INTERVAL 1 MINUTE * ({dep_hhmm} % 100)
            )
        """
        try:
            import airportsdata

            iata_map = airportsdata.load("IATA")
            tz_rows = [(code, info["tz"]) for code, info in iata_map.items() if info.get("tz")]
            tz_df = pd.DataFrame(tz_rows, columns=["iata", "tz_name"])
            con.register("airport_tz", tz_df)
            tz_join_sql = f"LEFT JOIN airport_tz tz ON tz.iata = TRIM(CAST(src.{c_origin} AS VARCHAR))"
            local_dep_expr = f"timezone(COALESCE(tz.tz_name, 'UTC'), {naive_dep_expr})"
        except Exception:
            local_dep_expr = f"({naive_dep_expr})::TIMESTAMPTZ"

        ts_expr = f"""
            {local_dep_expr} AS sched_dep_ts,
            {local_dep_expr} + INTERVAL 1 MINUTE * {block_int} AS sched_arr_ts,
        """

    out_str = str(parquet_out).replace("'", "''")
    con.execute(
        f"""
        COPY (
            WITH raw AS (
                SELECT
                    CAST(src.{c_date} AS DATE) AS fl_date,
                    TRIM(CAST(src.{c_carrier} AS VARCHAR)) AS carrier,
                    TRIM(CAST(src.{c_tail} AS VARCHAR)) AS tail_num,
                    TRIM(CAST(src.{c_flnum} AS VARCHAR)) AS fl_num,
                    TRIM(CAST(src.{c_origin} AS VARCHAR)) AS origin,
                    TRIM(CAST(src.{c_dest} AS VARCHAR)) AS dest,
                    TRY_CAST(src.{c_dep_delay} AS DOUBLE) AS dep_delay_min,
                    TRY_CAST(src.{c_arr_delay} AS DOUBLE) AS arr_delay_min,
                    TRY_CAST(src.{c_block} AS DOUBLE) AS sched_block_min,
                    COALESCE(TRY_CAST(src.{c_cancelled} AS DOUBLE), 0.0) AS cancelled,
                    COALESCE(TRY_CAST(src.{c_diverted} AS DOUBLE), 0.0) AS diverted,
                    {ts_expr}
                FROM read_csv_auto('{csv_path_str}', header=true, union_by_name=true, ignore_errors=true, sample_size=20000) src
                {tz_join_sql}
            )
            SELECT
                fl_date,
                carrier,
                tail_num,
                carrier || fl_num AS flight_id,
                origin,
                dest,
                sched_dep_ts,
                sched_arr_ts,
                sched_dep_ts + to_seconds(CAST(ROUND(dep_delay_min * 60.0) AS BIGINT)) AS actual_dep_ts,
                sched_arr_ts + to_seconds(CAST(ROUND(arr_delay_min * 60.0) AS BIGINT)) AS actual_arr_ts,
                dep_delay_min,
                arr_delay_min,
                sched_block_min
            FROM raw
            WHERE cancelled = 0.0
              AND diverted = 0.0
              AND tail_num IS NOT NULL
              AND tail_num <> ''
              AND sched_dep_ts IS NOT NULL
              AND sched_arr_ts IS NOT NULL
              AND dep_delay_min IS NOT NULL
              AND arr_delay_min IS NOT NULL
              AND sched_block_min > 15
        ) TO '{out_str}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """
    )
    con.close()
    return parquet_out


def build_feature_dataset(
    raw_parquet: Path = RAW_PARQUET,
    features_parquet: Path = FEATURES_PARQUET,
) -> pd.DataFrame:
    """
    Compute the 10 route-agnostic, scale-invariant features in DuckDB SQL over Parquet
    using pure O(N log N) RANGE window functions (zero quadratic joins), scaling cleanly
    from 25K sample rows to 7M+ full-year US BTS flights in seconds.
    """
    assert_transferable_features(FEATURE_NAMES)
    features_parquet.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(":memory:")
    raw_str = str(raw_parquet).replace("'", "''")
    feat_str = str(features_parquet).replace("'", "''")

    con.execute(
        f"""
        COPY (
            WITH base AS (
                SELECT
                    ROW_NUMBER() OVER (ORDER BY sched_dep_ts, tail_num, flight_id) AS row_id,
                    *
                FROM read_parquet('{raw_str}')
            ),
            rotations AS (
                SELECT
                    b.*,
                    ROW_NUMBER() OVER (
                        PARTITION BY tail_num, fl_date
                        ORDER BY sched_dep_ts
                    ) AS leg_number_of_day,
                    LAG(sched_arr_ts) OVER (
                        PARTITION BY tail_num, fl_date
                        ORDER BY sched_dep_ts
                    ) AS prev_sched_arr_ts,
                    COALESCE(
                        LAG(arr_delay_min) OVER (
                            PARTITION BY tail_num, fl_date
                            ORDER BY sched_dep_ts
                        ),
                        0.0
                    ) AS prev_leg_arr_delay_min
                FROM base b
            ),
            events AS (
                SELECT
                    row_id,
                    origin AS airport,
                    sched_dep_ts AS ev_ts,
                    0 AS is_arrival,
                    0 AS is_delayed_15
                FROM base
                UNION ALL
                SELECT
                    row_id,
                    dest AS airport,
                    sched_arr_ts AS ev_ts,
                    1 AS is_arrival,
                    CASE WHEN arr_delay_min > 15.0 THEN 1 ELSE 0 END AS is_delayed_15
                FROM base
            ),
            hourly_buckets AS (
                SELECT
                    airport,
                    date_trunc('hour', ev_ts) AS hr_bucket,
                    COUNT(*)::DOUBLE AS hourly_flights
                FROM events
                GROUP BY airport, date_trunc('hour', ev_ts)
            ),
            airport_baselines AS (
                SELECT
                    airport,
                    GREATEST(MEDIAN(hourly_flights), 1.0) AS baseline_median_hourly
                FROM hourly_buckets
                GROUP BY airport
            ),
            windowed_events AS (
                SELECT
                    row_id,
                    is_arrival,
                    COUNT(*) OVER (
                        PARTITION BY airport
                        ORDER BY ev_ts
                        RANGE BETWEEN INTERVAL 30 MINUTE PRECEDING AND INTERVAL 30 MINUTE FOLLOWING
                    )::DOUBLE AS moves_1h,
                    SUM(is_arrival) OVER (
                        PARTITION BY airport
                        ORDER BY ev_ts
                        RANGE BETWEEN INTERVAL 60 MINUTE PRECEDING AND INTERVAL 1 SECOND PRECEDING
                    )::DOUBLE AS inbound_arr_1h,
                    SUM(CASE WHEN is_arrival = 1 THEN is_delayed_15 ELSE 0 END) OVER (
                        PARTITION BY airport
                        ORDER BY ev_ts
                        RANGE BETWEEN INTERVAL 60 MINUTE PRECEDING AND INTERVAL 1 SECOND PRECEDING
                    )::DOUBLE AS inbound_del_1h
                FROM events
            ),
            dep_metrics AS (
                SELECT
                    row_id,
                    moves_1h AS origin_1h_moves,
                    CASE
                        WHEN COALESCE(inbound_arr_1h, 0.0) > 0.0
                        THEN COALESCE(inbound_del_1h, 0.0) / inbound_arr_1h
                        ELSE 0.0
                    END AS origin_inbound_delay_rate_1h
                FROM windowed_events
                WHERE is_arrival = 0
            ),
            arr_metrics AS (
                SELECT
                    row_id,
                    moves_1h AS dest_1h_moves
                FROM windowed_events
                WHERE is_arrival = 1
            )
            SELECT
                r.row_id,
                r.fl_date,
                r.flight_id,
                r.tail_num,
                r.origin,
                r.dest,
                r.sched_dep_ts,
                r.sched_arr_ts,
                r.dep_delay_min,
                r.arr_delay_min,
                CASE WHEN r.arr_delay_min > 15.0 THEN 1 ELSE 0 END AS target_delay_15,
                CASE WHEN r.arr_delay_min > 45.0 THEN 1 ELSE 0 END AS target_delay_45,
                -- Strictly route-agnostic features:
                CAST(r.prev_leg_arr_delay_min AS DOUBLE) AS prev_leg_arr_delay_min,
                CAST(
                    CASE
                        WHEN r.prev_sched_arr_ts IS NULL THEN 180.0
                        ELSE GREATEST(-60.0, LEAST(360.0, epoch(r.sched_dep_ts - r.prev_sched_arr_ts) / 60.0))
                    END AS DOUBLE
                ) AS turnaround_slack_min,
                CAST(
                    CASE
                        WHEN r.prev_sched_arr_ts IS NULL THEN 180.0
                        ELSE GREATEST(
                            -180.0,
                            LEAST(
                                360.0,
                                (epoch(r.sched_dep_ts - r.prev_sched_arr_ts) / 60.0) - r.prev_leg_arr_delay_min
                            )
                        )
                    END AS DOUBLE
                ) AS effective_slack_min,
                CAST(r.leg_number_of_day AS DOUBLE) AS leg_number_of_day,
                CAST(dm.origin_inbound_delay_rate_1h AS DOUBLE) AS origin_inbound_delay_rate_1h,
                CAST(dm.origin_1h_moves / COALESCE(ab_orig.baseline_median_hourly, 1.0) AS DOUBLE) AS origin_congestion_ratio,
                CAST(am.dest_1h_moves / COALESCE(ab_dest.baseline_median_hourly, 1.0) AS DOUBLE) AS dest_congestion_ratio,
                CAST(r.sched_block_min AS DOUBLE) AS sched_block_min,
                CAST(EXTRACT(HOUR FROM r.sched_dep_ts AT TIME ZONE 'UTC') AS DOUBLE) AS hour_of_day,
                CAST(EXTRACT(ISODOW FROM r.sched_dep_ts AT TIME ZONE 'UTC') AS DOUBLE) AS day_of_week
            FROM rotations r
            JOIN dep_metrics dm ON dm.row_id = r.row_id
            JOIN arr_metrics am ON am.row_id = r.row_id
            LEFT JOIN airport_baselines ab_orig ON ab_orig.airport = r.origin
            LEFT JOIN airport_baselines ab_dest ON ab_dest.airport = r.dest
            ORDER BY r.sched_dep_ts, r.row_id
        ) TO '{feat_str}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """
    )

    select_cols = ", ".join(
        ["fl_date", "origin", "dest", "arr_delay_min", "target_delay_15", "target_delay_45"]
        + [f"CAST({col} AS FLOAT) AS {col}" for col in FEATURE_NAMES]
    )
    df = con.execute(f"SELECT {select_cols} FROM read_parquet('{feat_str}')").df()
    con.close()
    return df
