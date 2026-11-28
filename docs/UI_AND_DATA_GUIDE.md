# TailGraph — Web UI & Data Interpretation Guide

This guide explains every section, visual indicator, and metric displayed in the **TailGraph** web interface, and how to read cascading aircraft rotation risk at a glance.

---

## 1. Header Bar & Mode Toggle

At the top of the screen, you will see two status controls:

- **Data Feed Pill** (e.g., `Replay Mode (US BTS + Global Disruption Scenario)` or `FlightAware AeroAPI Live (MEX)`): Shows which data source is currently feeding the in-memory rotation graph.
- **Global Live Mode Switch:**
  - **Off (Replay Mode — Default):** Runs completely offline at zero API cost using the bundled multi-hub disruption scenario (`ORD`, `ATL`, `JFK`, `LAX`, `MEX`, `ICN`, `LHR`, `NRT`, `YYZ`). You can step time forward and backward to watch delays cascade.
  - **On (Global Live Mode):** Queries the cached live adapter (`FlightAware AeroAPI` if `AEROAPI_KEY` is set, or `AviationStack` if `AVIATIONSTACK_API_KEY` is set) keyed by the selected global airport IATA code. If no live API key is configured, it transparently falls back to the **Global Hub Mirror** so you can still inspect global rotations.

> **Why US BTS models work on global hubs (`MEX`, `ICN`, `LHR`, `NRT`, `YYZ`):** TailGraph never uses airport codes, airline IDs, or tail numbers as model inputs. It scores flights strictly on physical turnaround slack and relative congestion ratios, which transfer zero-shot to any airport in the world.

---

## 2. Omni-Search & Quick Presets

The top search bar accepts three types of queries and automatically routes to the right view:

| Query Type | Examples | What Happens |
| :--- | :--- | :--- |
| **3-Letter IATA Hub** | `MEX`, `ICN`, `LHR`, `NRT`, `YYZ`, `ORD` | Loads the **Hub Congestion Monitor** for that airport and automatically loads the highest-risk departing aircraft chain. |
| **Aircraft Tail Registration** | `XA-AMX`, `HL7644`, `G-XWBA`, `JA891A`, `C-FITU`, `N841TG` | Loads that aircraft's full daily rotation (`Leg 1 → Leg 2 → ...`). |
| **Flight Number** | `AM680`, `KE702`, `BA906`, `UA1189` | Resolves the operating aircraft tail, highlights that specific leg in the timeline, and displays its **Upstream/Downstream Blast Radius**. |

Below the search bar, **Rotations** pills let you jump between showcase disruption scenarios (such as `XA-AMX` morning fog at `MEX` or `JA891A` buffer recovery at `NRT`), and **Hubs** pills switch the active airport congestion panel.

---

## 3. Replay Simulation Clock (Replay Mode Only)

When Replay Mode is active, the **Replay Clock** bar displays the current simulated UTC timestamp (e.g., `11:30 UTC`) and live fleet counts (`landed`, `en route`, `scheduled`).

- **`−90m` / `Step +90m` / `Reset`:** Moves the simulation clock across the disruption day (`POST /api/replay/step`).
- **Causal Projection:** TailGraph strictly avoids looking into the future:
  - Flights that have already arrived before the clock show as **`Landed`** with exact realized arrival delays.
  - Flights currently in the air show as **`En Route`** (incorporating their actual pushback/departure delay).
  - Future flights show as **`Scheduled`**, and their risk updates dynamically as earlier legs land late and eat into turnaround buffers.

---

## 4. Horizontal Aircraft Rotation Timeline (`Leg 1 → Leg 2 → Leg 3`)

This is the centerpiece of TailGraph. It traces a single physical aircraft through every flight it operates that day from left to right.

### Chain Header Summary
- **Peak P(>15m):** The highest probability of a standard DOT delay (`>15 min` late) on any leg in this aircraft's chain.
- **Peak P(>45m):** The highest probability of a severe operational delay (`>45 min` late) on any leg in the chain.
- **Slack Absorbed:** Total minutes of upstream delay safely absorbed by ground turnaround buffers across the day (meaning the aircraft "recovered" part of an earlier delay on the ground).

### Turnaround Slack Connectors (Between Legs)
Each gray box between two adjacent legs measures whether the aircraft has enough ground time to absorb an incoming delay:

- **`sched` (Scheduled Turnaround Slack):** Planned ground time between the previous leg's scheduled arrival and the next leg's scheduled departure (`sched_dep − prev_sched_arr`).
- **`eff slack` (Effective Slack):** Remaining ground time *after* subtracting the incoming leg's observed or predicted (`p50`) arrival delay (`sched_dep − prev_est_arr`).
- **`absorbed` (Absorbed Delay):** How many minutes of the incoming delay were soaked up by extra buffer above the 28-minute minimum aircraft turnaround time.
- **Connector Status Badges:**
  - **Healthy Slack (`≥ 52 min` effective slack):** Comfortable ground buffer; incoming delays are unlikely to spill over.
  - **Tight Buffer (`35–51 min` effective slack):** Minimal margin; any gate hold or baggage/crew slowdown will propagate downstream.
  - **Slack Deficit (`< 35 min` effective slack):** The incoming plane arrives too late to complete a normal turnaround on schedule—delay is actively cascading to the next leg.

### Flight Leg Cards & Calibrated CQR Risk Bars
Click any leg card to inspect its exact model features below. Each card shows:

1. **Leg Number, Flight ID, Route & UTC Times:** Scheduled departure and arrival times in UTC.
2. **Status & Risk Tier Badge:**
   - `Landed`: Flight has arrived; delay is finalized (no uncertainty range).
   - `Nominal`: Low delay risk (`P(>15m) < 28%` and `p50 < +10m`).
   - `Elevated`: Moderate risk (`P(>15m) ≥ 28%` or `p50 ≥ +10m`).
   - `High Risk`: High likelihood of delay (`P(>15m) ≥ 52%`, `P(>45m) ≥ 25%`, or `p50 ≥ +22m`).
   - `Severe Cascade`: Critical cascading delay (`P(>15m) ≥ 78%`, `P(>45m) ≥ 45%`, or `p50 ≥ +40m`).
3. **Calibrated 80% Conformal Delay Bar (`p10` — `p50` — `p90`):**
   - The horizontal track spans **`−25 min` (early)** on the left to **`+95 min` (late)** on the right.
   - **Gray vertical hairline (`0m`):** Exactly on time.
   - **Red vertical hairline (`+15m`):** Official DOT delay threshold.
   - **Shaded colored bar (`[p10, p90]`):** The **Calibrated 80% Conformalized Quantile Regression (CQR) interval**. Rather than giving a single guess, TailGraph shows the plausible arrival window (`p10` optimistic bound to `p90` pessimistic bound). A wider bar indicates higher operational uncertainty (e.g., severe hub congestion or a late-day leg).
   - **Solid dark vertical pin (`p50`):** The median predicted arrival delay.
4. **Calibrated Probabilities (`P(>15m)` & `P(>45m)`):** Platt-calibrated probabilities that the flight arrives more than 15 minutes or more than 45 minutes late.

---

## 5. Leg Inspector & Rotation Blast Radius (Bottom Left)

Selecting any leg in the timeline populates the **Leg Inspector**, showing the exact **10 route-agnostic features** passed to LightGBM (`model.txt`):

| Feature | Meaning | Impact on Delay Risk |
| :--- | :--- | :--- |
| **Prev Leg Arrival Delay (min)** | Incoming delay from the prior leg on this same tail (`0` for Leg 1). | Higher incoming delay directly feeds cascading risk. |
| **Scheduled Turnaround Slack (min)** | Planned ground time before this leg (`180m` for Leg 1 overnight start). | Longer planned ground turns act as shock absorbers. |
| **Effective Slack** | `turnaround_slack_min − prev_leg_arr_delay_min`. | **#1 strongest predictor.** Negative or `<35m` values signal an unavoidable cascade. |
| **Rotation Leg # of Day** | Ordinal leg (`1, 2, 3, ...`) for this aircraft today. | Later legs accumulate compounding operational variance. |
| **Origin 1h Inbound Delay Rate** | Share (`0%–100%`) of flights arriving at the departure airport in the past 60 minutes delayed `>15m`. | Real-time proxy for local weather, ATC ground delay programs, or runway bottlenecks. |
| **Origin Congestion Ratio** | Scheduled movements at the departure airport in the current 1-hour bank divided by that airport's median hourly traffic. | `>1.25×` indicates a peak departure/arrival push competing for gates and runways. |
| **Dest Congestion Ratio** | Same relative 1-hour bank ratio at the destination airport around scheduled arrival. | High arrival bank density increases airborne holding and taxi-in times. |
| **Scheduled Block Duration (min)** | Planned gate-to-gate flight time. | Longer flights have slightly more cruise-speed recovery margin, but higher exposure to en-route weather. |
| **Departure Hour (UTC)** | Hour of day (`0–23`). | Captures diurnal traffic buildup and afternoon convective weather patterns. |
| **Day of Week (ISO 1–7)** | `1` = Monday through `7` = Sunday. | Captures peak travel days (e.g., Fridays/Sundays). |

At the bottom of this card, **Rotation Blast Radius** lists how many **upstream legs** precede the selected flight and which specific **downstream flights** on this aircraft will inherit any delay if this leg slips.

---

## 6. Hub Congestion Monitor (Bottom Right)

Displays real-time traffic pressure for the active airport IATA code (e.g., `MEX`, `ICN`, `LHR`, `ORD`):

- **Congestion Ratio (`e.g., 1.45×`):** Current 1-hour scheduled movements divided by that airport's median active hour. Because it is a ratio, `1.5×` means the same thing at a 10-flight/hour regional airport and a 120-flight/hour mega-hub.
- **1h Inbound Delayed (`e.g., 42%`):** Fraction of inbound arrivals over the last hour delayed `>15 min` (with raw counts like `5 of 12`). A sudden spike here warns of an active hub disruption before outbound flights even push back.
- **Hourly Schedule Bank Profile (`05:00–22:00 UTC`):** Vertical sparkbars showing traffic waves across the day. **Blue bars** mark peak banks (`≥ 1.25×` median hourly traffic); gray bars mark normal/off-peak hours.
- **Highest-Risk Hub Departures:** Lists departures from this hub sorted by upcoming/en-route delay risk first (`P(>15m)` and `p50`). Click any flight row to immediately load its aircraft rotation chain into the timeline above.

---

## 7. Model Validation, Calibration & Zero-Shot Transfer Panel

At the bottom of the page, expand **Model Validation, Conformal Calibration & Zero-Shot Global Hub Transferability** (`<details>`) to inspect the offline training audit exported from `ml/train.py`:

- **Conformal CQR & Out-of-Time Test:** Sample sizes (`train` / `calibration` / `test`), binary `AUC (>15m)` and `AUC (>45m)`, empirical coverage of the 80% prediction interval, and `p50` median absolute error (MAE).
- **Feature-Group Ablation Study:** Demonstrates how adding aircraft rotation & turnaround slack (`+17–20` AUC points over schedule-only) and 1-hour hub congestion improves predictive accuracy.
- **Zero-Shot Unseen Hubs:** Shows model performance on major hubs (`JFK`, `LAX`, `SFO`) that were completely excluded during training—empirically validating that the route-agnostic model generalizes to unseen global hubs.
- **Top LightGBM Gain Shares:** Ranks which of the 10 route-agnostic features contributed most to the model's splits.
