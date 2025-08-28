# app.py
# -------------------------------------------------------------
# Cell Therapy Manufacturing Suite Capacity Modeler
# -------------------------------------------------------------
# Streamlit app to simulate annual throughput (# of lots completed)
# under two operating modes:
#   1) Dedicated Suites (each lot ties up a room for full cycle)
#   2) Ballroom Suites (rooms shared; up to N processing sessions/room/day)
#
# Adjustable parameters include:
#   - Batch starts (batch size, start cadence)
#   - Cycle time & processing-day pattern
#   - Rooms, incubators/shelves
#   - Staffing (operators available, operators per session)
#
# Outputs:
#   - Lots started and completed within a 1-year horizon
#   - Resource utilizations (rooms, incubator shelves, operators)
#   - Bottleneck identification (which constraint blocks most starts)
#   - NEW: Export to Excel (summary + daily details + assumptions)
#   - NEW: Gantt view of lot occupancy across the horizon
#   - NEW: Download a ready-to-deploy GitHub repo ZIP (app.py, requirements.txt, README.md)
# -------------------------------------------------------------

from __future__ import annotations
import math
from dataclasses import dataclass
from typing import List, Dict, Tuple

import io
import zipfile
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# -------------------------
# Utility data structures
# -------------------------

@dataclass
class Params:
    horizon_days: int = 365
    cycle_length_days: int = 180              # ~6 months
    processing_days_per_lot: int = 20         # number of touch/processing days per lot over cycle
    session_hours: int = 6                    # hours per processing session
    operators_per_session: int = 4            # operators needed per session

    rooms: int = 4                            # cleanrooms available

    incubators: int = 8                       # default max that fits
    shelves_per_incubator: int = 4
    shelves_per_lot: int = 4                  # each lot needs 4 shelves for entire cycle

    available_operators: int = 16             # total operators available per day

    batch_size: int = 1                       # number of lots attempted to start each cadence
    start_every_n_days: int = 7               # cadence of attempting lot starts (days)

    # Ballroom-specific
    sessions_per_room_per_day_ballroom: int = 3  # overlap per room per day (max 3)

    # Horizon real-world start date (for Gantt axis labels)
    horizon_start: date = date(date.today().year, 1, 1)

    # Random seed for reproducibility (not required but handy if we add randomness later)
    seed: int = 42


@dataclass
class Results:
    lots_started: int
    lots_completed: int
    active_lots_peak: int
    shelves_utilization_avg: float
    rooms_utilization_avg: float
    operator_utilization_avg: float
    bottleneck_counts: Dict[str, int]
    daily_df: pd.DataFrame
    lot_schedule_df: pd.DataFrame  # per-lot start/end (calendar dates)
    proc_events_df: pd.DataFrame   # per-lot per-processing-day events (calendar dates)


# -------------------------
# Core model helpers
# -------------------------

def compute_processing_offsets(cycle_length_days: int, n_processing_days: int) -> List[int]:
    """Evenly space processing day offsets across the cycle.
    Example: 20 days over 180-day cycle.
    Returns integer offsets (day indices from start).
    """
    if n_processing_days <= 0:
        return []
    # Use linspace then round to nearest int and make unique & sorted
    raw = np.linspace(0, max(0, cycle_length_days - 1), num=n_processing_days)
    offs = np.unique(np.round(raw).astype(int))
    # Ensure we have exactly requested count if possible by adjusting at the tail
    while len(offs) < n_processing_days:
        offs = np.append(offs, cycle_length_days - 1)
    return offs.tolist()


def sessions_capacity_per_day(mode: str, p: Params) -> int:
    """Max # processing sessions executable in a single day given mode, rooms, and staffing.
    We assume:
      - Each session requires `operators_per_session` operators for ~`session_hours` (single session per operator/shift assumed)
      - Dedicated: at most one session per room per day (since a room hosts exactly one lot)
      - Ballroom: up to `sessions_per_room_per_day_ballroom` sessions per room per day (overlaps via shifts/slots)
    The staffing cap is floor(available_operators / operators_per_session).
    """
    staffing_cap = p.available_operators // p.operators_per_session
    if mode == "dedicated":
        return max(0, min(p.rooms, staffing_cap))
    elif mode == "ballroom":
        return max(0, min(p.rooms * p.sessions_per_room_per_day_ballroom, staffing_cap))
    else:
        raise ValueError("mode must be 'dedicated' or 'ballroom'")


def concurrent_lot_limit(mode: str, p: Params) -> int:
    """Max simultaneous active lots limited by:
       - incubator shelves for both modes (shelves_per_lot for entire cycle)
       - rooms for dedicated mode (each lot ties a room for the whole cycle)
    """
    shelf_slots = (p.incubators * p.shelves_per_incubator) // p.shelves_per_lot
    if mode == "dedicated":
        return max(0, min(shelf_slots, p.rooms))
    else:
        return max(0, shelf_slots)


def simulate(mode: str, p: Params) -> Results:
    rng = np.random.default_rng(p.seed)

    H = p.horizon_days
    cycle = p.cycle_length_days

    # Extend arrays beyond horizon to avoid end-effects when validating starts late in the year
    EXT = cycle + 1
    T = H + EXT

    # Per-day capacities and usage trackers
    sess_cap = sessions_capacity_per_day(mode, p)
    sessions_used = np.zeros(T, dtype=int)

    lot_cap = concurrent_lot_limit(mode, p)
    active_lots_count = np.zeros(T, dtype=int)

    # Precompute processing day offsets for any lot
    proc_offsets = compute_processing_offsets(cycle, p.processing_days_per_lot)

    # Active lots represented as (lot_id, start_day, end_day)
    active_lots: List[Tuple[int, int, int]] = []
    finished_lots: List[Tuple[int, int, int]] = []

    lot_id_counter = 0

    # Bottleneck diagnostics when we attempt a start
    bottleneck_counts = {"shelves/rooms": 0, "daily_sessions": 0}

    lots_started = 0

    # For Gantt / events
    lot_rows: List[Dict] = []
    event_rows: List[Dict] = []

    # Attempt to start lots over the horizon on cadence days
    for day in range(H):
        # Purge finished lots (not strictly necessary with arrays, but keep list clean)
        still_active = []
        for lid, s, e in active_lots:
            if e > day:
                still_active.append((lid, s, e))
            else:
                finished_lots.append((lid, s, e))
        active_lots = still_active

        # on cadence days, try to start up to batch_size lots
        if p.start_every_n_days > 0 and (day % p.start_every_n_days == 0):
            starts_remaining = p.batch_size
            while starts_remaining > 0:
                starts_remaining -= 1

                # First, check concurrent lot limits across the full occupancy window [day, day+cycle)
                can_fit_concurrent = True
                for d in range(day, min(day + cycle, T)):
                    if active_lots_count[d] + 1 > lot_cap:
                        can_fit_concurrent = False
                        break

                if not can_fit_concurrent:
                    bottleneck_counts["shelves/rooms"] += 1
                    continue

                # Next, check per-day session capacity for every processing day of this prospective lot
                can_fit_sessions = True
                for off in proc_offsets:
                    d = day + off
                    if d >= T:
                        continue
                    if sessions_used[d] + 1 > sess_cap:
                        can_fit_sessions = False
                        break

                if not can_fit_sessions:
                    bottleneck_counts["daily_sessions"] += 1
                    continue

                # If both pass, commit the lot
                lots_started += 1
                lot_id_counter += 1
                lid = lot_id_counter
                end_day = day + cycle
                active_lots.append((lid, day, end_day))
                # Update occupancy and sessions
                active_lots_count[day:end_day] += 1
                for off in proc_offsets:
                    d = day + off
                    if d < T:
                        sessions_used[d] += 1
                        # record an event (processing session)
                        ev_date = p.horizon_start + timedelta(days=int(d))
                        event_rows.append({
                            "lot_id": lid,
                            "mode": mode,
                            "event": "processing",
                            "day_index": int(d),
                            "date": ev_date,
                        })

                # record lot row for gantt
                start_date = p.horizon_start + timedelta(days=int(day))
                end_date = p.horizon_start + timedelta(days=int(end_day))
                lot_rows.append({
                    "lot_id": lid,
                    "mode": mode,
                    "start_day": int(day),
                    "end_day": int(end_day),
                    "start": start_date,
                    "end": end_date,
                    "completed_within_horizon": end_day <= H,
                })

    # Tally finished lots within horizon
    lots_completed = sum(1 for lid, s, e in active_lots + finished_lots if e <= H)

    # Utilizations
    total_shelves = p.incubators * p.shelves_per_incubator
    shelves_in_use = active_lots_count[:H] * p.shelves_per_lot
    shelves_utilization_avg = float(np.mean(shelves_in_use / total_shelves)) if total_shelves > 0 else 0.0

    if mode == "dedicated" and p.rooms > 0:
        rooms_utilization_avg = float(np.mean(active_lots_count[:H] / p.rooms))
    elif mode == "ballroom" and p.rooms > 0:
        # rooms not occupied full-time by a given lot; approximate with session-time fraction
        # Proxy: fraction of daily session capacity used vs rooms * sessions_per_room_per_day
        denom = p.rooms * (p.sessions_per_room_per_day_ballroom if p.sessions_per_room_per_day_ballroom > 0 else 1)
        rooms_utilization_avg = float(np.mean(np.minimum(sessions_used[:H], denom) / denom)) if denom > 0 else 0.0
    else:
        rooms_utilization_avg = 0.0

    sess_cap_daily = np.full(H, sessions_capacity_per_day(mode, p))
    operator_utilization_avg = float(np.mean(np.divide(sessions_used[:H], sess_cap_daily, where=sess_cap_daily>0))) if sess_cap_daily[0] > 0 else 0.0

    # Daily dataframe for optional download/inspection
    daily_df = pd.DataFrame({
        "day": np.arange(H),
        "date": [p.horizon_start + timedelta(days=int(x)) for x in range(H)],
        "active_lots": active_lots_count[:H],
        "sessions_used": sessions_used[:H],
        "sessions_capacity": sessions_capacity_per_day(mode, p),
        "shelves_in_use": shelves_in_use,
        "total_shelves": total_shelves,
    })

    lot_schedule_df = pd.DataFrame(lot_rows)
    proc_events_df = pd.DataFrame(event_rows)

    return Results(
        lots_started=lots_started,
        lots_completed=lots_completed,
        active_lots_peak=int(np.max(active_lots_count[:H]) if H > 0 else 0),
        shelves_utilization_avg=shelves_utilization_avg,
        rooms_utilization_avg=rooms_utilization_avg,
        operator_utilization_avg=operator_utilization_avg,
        bottleneck_counts=bottleneck_counts,
        daily_df=daily_df,
        lot_schedule_df=lot_schedule_df,
        proc_events_df=proc_events_df,
    )


# -------------------------
# Streamlit UI
# -------------------------

st.set_page_config(
    page_title="Cell Therapy Capacity Modeler",
    page_icon="🧪",
    layout="wide",
)

st.markdown("""
# 🧪 Cell Therapy Suite Capacity Modeler
A lightweight simulator to estimate **annual throughput (lots completed in 1 year)** for a cell therapy manufacturing facility under two operating modes:
**Dedicated Suites** and **Ballroom Suites**.

Use the controls to adjust assumptions like **cycle time**, **rooms**, **incubators/shelves**, and **staffing**.
The model checks feasibility of new lot starts on a cadence and blocks starts when a constraint would be violated.
""")

with st.expander("Model scope & key simplifying assumptions (click to expand)", expanded=True):
    st.markdown("""
- **Process type:** Autologous cell therapy.
- **Cycle length:** Defaults to **6 months (180 days)**.
- **Processing days:** **20** discrete processing/touch days per lot, **evenly spaced** across the cycle.
- **Session:** Each processing day is a **6‑hour** session needing **4 operators**.
- **Incubation:** Each lot requires **4 shelves** for the entire cycle. Shelves live on incubators; default **8 incubators × 4 shelves** each (total 32 shelves).
- **Rooms:** Adjustable cleanroom count. In **Dedicated** mode, each lot ties up one room for the full cycle. In **Ballroom** mode, rooms are shared.
- **Staffing cap:** Max sessions/day limited by ⌊available operators / operators per session⌋.
- **Daily session cap:**
  - **Dedicated:** ≤ min(rooms, staffing cap) sessions/day (at most one session per room/day).
  - **Ballroom:** ≤ min(rooms × *overlap per room per day*, staffing cap). Default overlap = **3**.
- **Starts cadence:** Attempt to start `batch_size` lots every `start_every_n_days` days (defaults: **1** lot **weekly**). A start is admitted only if **all** its processing days and full-cycle occupancy fit capacity.
- **Throughput metric:** **Lots completed within a 365‑day horizon**.
- **Intent:** This is a **first‑order planning tool** for relative sizing and bottleneck discovery—not a GMP scheduler. Real facilities must consider cleaning, setup/teardown, environmental monitoring, failures, hold‑time windows, QA/QC lead times, maintenance, operator shifts, holidays, and campaign sequencing.
""")

# Sidebar controls
st.sidebar.header("Global Inputs")

# Baseline defaults derived from the brief
horizon_days = st.sidebar.number_input("Horizon (days)", min_value=90, max_value=1095, value=365, step=15)
# Choose a calendar start for nicer Gantt axes
horizon_start = st.sidebar.date_input("Horizon calendar start", value=date(date.today().year, 1, 1))

cycle_length_days = st.sidebar.number_input("Cycle length (days)", min_value=60, max_value=540, value=180, step=5)
processing_days_per_lot = st.sidebar.number_input("Processing days per lot", min_value=5, max_value=60, value=20, step=1)
session_hours = st.sidebar.number_input("Hours per processing session", min_value=2, max_value=12, value=6, step=1)
operators_per_session = st.sidebar.number_input("Operators per session", min_value=1, max_value=12, value=4, step=1)

st.sidebar.markdown("---")
rooms = st.sidebar.number_input("Rooms (cleanrooms)", min_value=1, max_value=50, value=4, step=1)
incubators = st.sidebar.number_input("Incubators", min_value=0, max_value=50, value=8, step=1)
shelves_per_incubator = st.sidebar.number_input("Shelves per incubator", min_value=1, max_value=20, value=4, step=1)
shelves_per_lot = st.sidebar.number_input("Shelves required per lot", min_value=1, max_value=20, value=4, step=1)

st.sidebar.markdown("---")
available_operators = st.sidebar.number_input("Available operators (total)", min_value=0, max_value=500, value=16, step=1)

st.sidebar.markdown("---")
batch_size = st.sidebar.number_input("Batch size (lots attempted per cadence)", min_value=1, max_value=50, value=1, step=1)
start_every_n_days = st.sidebar.number_input("Start cadence (days)", min_value=1, max_value=60, value=7, step=1)

st.sidebar.markdown("---")
sessions_per_room_per_day_ballroom = st.sidebar.slider(
    "Ballroom: overlap per room per day (sessions)", min_value=1, max_value=3, value=3
)

p_common = Params(
    horizon_days=int(horizon_days),
    cycle_length_days=int(cycle_length_days),
    processing_days_per_lot=int(processing_days_per_lot),
    session_hours=int(session_hours),
    operators_per_session=int(operators_per_session),
    rooms=int(rooms),
    incubators=int(incubators),
    shelves_per_incubator=int(shelves_per_incubator),
    shelves_per_lot=int(shelves_per_lot),
    available_operators=int(available_operators),
    batch_size=int(batch_size),
    start_every_n_days=int(start_every_n_days),
    sessions_per_room_per_day_ballroom=int(sessions_per_room_per_day_ballroom),
    horizon_start=horizon_start,
)

# Helper to assemble Excel bytes

def build_excel_bytes(p: Params, res_ded: Results, res_ball: Results) -> bytes:
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        # Assumptions sheet
        pd.DataFrame([
            ["Horizon (days)", p.horizon_days],
            ["Horizon start", p.horizon_start.isoformat()],
            ["Cycle length (days)", p.cycle_length_days],
            ["Processing days per lot", p.processing_days_per_lot],
            ["Session hours", p.session_hours],
            ["Operators per session", p.operators_per_session],
            ["Rooms", p.rooms],
            ["Incubators", p.incubators],
            ["Shelves per incubator", p.shelves_per_incubator],
            ["Shelves per lot", p.shelves_per_lot],
            ["Available operators", p.available_operators],
            ["Batch size", p.batch_size],
            ["Start cadence (days)", p.start_every_n_days],
            ["Ballroom overlap/room/day", p.sessions_per_room_per_day_ballroom],
        ], columns=["Parameter", "Value"]).to_excel(writer, sheet_name="Assumptions", index=False)

        # Summary sheet
        summary = pd.DataFrame([
            ["Dedicated", res_ded.lots_started, res_ded.lots_completed, res_ded.active_lots_peak,
             res_ded.shelves_utilization_avg, res_ded.rooms_utilization_avg, res_ded.operator_utilization_avg],
            ["Ballroom", res_ball.lots_started, res_ball.lots_completed, res_ball.active_lots_peak,
             res_ball.shelves_utilization_avg, res_ball.rooms_utilization_avg, res_ball.operator_utilization_avg],
        ], columns=["Mode", "Lots Started", "Lots Completed", "Peak Active Lots",
                    "Shelves Util Avg", "Rooms Util Avg", "Operator Util Avg"])
        summary.to_excel(writer, sheet_name="Summary", index=False)

        res_ded.daily_df.to_excel(writer, sheet_name="Dedicated_Daily", index=False)
        res_ball.daily_df.to_excel(writer, sheet_name="Ballroom_Daily", index=False)

        # Optional: schedules/events
        if not res_ded.lot_schedule_df.empty:
            res_ded.lot_schedule_df.to_excel(writer, sheet_name="Dedicated_LotSchedule", index=False)
        if not res_ball.lot_schedule_df.empty:
            res_ball.lot_schedule_df.to_excel(writer, sheet_name="Ballroom_LotSchedule", index=False)
        if not res_ded.proc_events_df.empty:
            res_ded.proc_events_df.to_excel(writer, sheet_name="Dedicated_ProcEvents", index=False)
        if not res_ball.proc_events_df.empty:
            res_ball.proc_events_df.to_excel(writer, sheet_name="Ballroom_ProcEvents", index=False)

    return output.getvalue()


# Tabs for modes
TAB_DEDICATED, TAB_BALLROOM = st.tabs(["🏷️ Dedicated Suites", "🧰 Ballroom Suites"])

# --------------- Dedicated ---------------
with TAB_DEDICATED:
    st.subheader("Dedicated Suites")
    st.caption("Each lot ties up one room for the entire cycle. One session max per room per day.")

    p_ded = p_common
    res_ded = simulate("dedicated", p_ded)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Lots **Started** (1yr)", f"{res_ded.lots_started}")
    c2.metric("Lots **Completed** (1yr)", f"{res_ded.lots_completed}")
    c3.metric("Peak **Active Lots**", f"{res_ded.active_lots_peak}")
    c4.metric("Daily Session Cap", f"{sessions_capacity_per_day('dedicated', p_ded)}")

    st.markdown("### Bottlenecks (attempt blocks)")
    bn_df = pd.DataFrame([
        {"Constraint": k, "Blocks": v} for k, v in res_ded.bottleneck_counts.items()
    ]).sort_values("Blocks", ascending=False)
    st.dataframe(bn_df, use_container_width=True, hide_index=True)

    st.markdown("### Utilization (averages across year)")
    u1, u2, u3 = st.columns(3)
    u1.metric("Shelves Utilization", f"{res_ded.shelves_utilization_avg*100:0.1f}%")
    u2.metric("Rooms Utilization", f"{res_ded.rooms_utilization_avg*100:0.1f}%")
    u3.metric("Operator Utilization", f"{res_ded.operator_utilization_avg*100:0.1f}%")

    st.markdown("### Gantt: Lot occupancy over horizon")
    if res_ded.lot_schedule_df.empty:
        st.info("No lots scheduled.")
    else:
        fig = px.timeline(res_ded.lot_schedule_df,
                          x_start="start", x_end="end", y="lot_id",
                          color="completed_within_horizon",
                          title="Dedicated lots (one lane per lot)")
        fig.update_yaxes(title="Lot ID", autorange="reversed")
        fig.update_xaxes(title="Date")
        st.plotly_chart(fig, use_container_width=True, theme="streamlit")

    with st.expander("Daily detail (downloadable)"):
        st.dataframe(res_ded.daily_df, use_container_width=True)
        st.download_button(
            label="Download daily detail (CSV)",
            data=res_ded.daily_df.to_csv(index=False).encode("utf-8"),
            file_name="dedicated_daily_detail.csv",
            mime="text/csv",
        )

# --------------- Ballroom ---------------
with TAB_BALLROOM:
    st.subheader("Ballroom Suites")
    st.caption("Rooms shared; up to N sessions per room per day (default 3).")

    p_ball = p_common
    res_ball = simulate("ballroom", p_ball)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Lots **Started** (1yr)", f"{res_ball.lots_started}")
    c2.metric("Lots **Completed** (1yr)", f"{res_ball.lots_completed}")
    c3.metric("Peak **Active Lots**", f"{res_ball.active_lots_peak}")
    c4.metric("Daily Session Cap", f"{sessions_capacity_per_day('ballroom', p_ball)}")

    st.markdown("### Bottlenecks (attempt blocks)")
    bn_df2 = pd.DataFrame([
        {"Constraint": k, "Blocks": v} for k, v in res_ball.bottleneck_counts.items()
    ]).sort_values("Blocks", ascending=False)
    st.dataframe(bn_df2, use_container_width=True, hide_index=True)

    st.markdown("### Utilization (averages across year)")
    u1, u2, u3 = st.columns(3)
    u1.metric("Shelves Utilization", f"{res_ball.shelves_utilization_avg*100:0.1f}%")
    u2.metric("Rooms Utilization (proxy)", f"{res_ball.rooms_utilization_avg*100:0.1f}%")
    u3.metric("Operator Utilization", f"{res_ball.operator_utilization_avg*100:0.1f}%")

    st.markdown("### Gantt: Lot occupancy over horizon")
    if res_ball.lot_schedule_df.empty:
        st.info("No lots scheduled.")
    else:
        fig2 = px.timeline(res_ball.lot_schedule_df,
                           x_start="start", x_end="end", y="lot_id",
                           color="completed_within_horizon",
                           title="Ballroom lots (one lane per lot)")
        fig2.update_yaxes(title="Lot ID", autorange="reversed")
        fig2.update_xaxes(title="Date")
        st.plotly_chart(fig2, use_container_width=True, theme="streamlit")

    with st.expander("Daily detail (downloadable)"):
        st.dataframe(res_ball.daily_df, use_container_width=True)
        st.download_button(
            label="Download daily detail (CSV)",
            data=res_ball.daily_df.to_csv(index=False).encode("utf-8"),
            file_name="ballroom_daily_detail.csv",
            mime="text/csv",
        )

# -------------------------
# Cross-mode exports (Excel + Repo ZIP)
# -------------------------

st.markdown("---")

# Run both modes once for exports built from current inputs
res_ded_all = simulate("dedicated", p_common)
res_ball_all = simulate("ballroom", p_common)

colA, colB = st.columns([1,1])

with colA:
    st.markdown("### 📊 Export results to Excel")
    xls_bytes = build_excel_bytes(p_common, res_ded_all, res_ball_all)
    st.download_button(
        label="Download Excel (assumptions + results).xlsx",
        data=xls_bytes,
        file_name="cell_therapy_capacity_results.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

with colB:
    st.markdown("### 📦 Download GitHub-ready repo ZIP")

    REQS = """
streamlit>=1.34
pandas>=2.0
numpy>=1.26
plotly>=5.20
openpyxl>=3.1
""".strip()

    README = """
# Cell Therapy Suite Capacity Modeler

A Streamlit app to simulate annual throughput for cell therapy manufacturing under **Dedicated** and **Ballroom** modes. Includes Excel export, Gantt views, and bottleneck diagnostics.

## Quick Start
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Key Assumptions (defaults)
- Cycle length: 180 days
- Processing days per lot: 20 (evenly spaced)
- Session: 6 hours, 4 operators
- Incubators: 8 × 4 shelves; 4 shelves/lot
- Rooms: 4
- Staffing: 16 operators available
- Starts: batch_size=1 every 7 days
- Ballroom overlap: 3 sessions/room/day

## Files
- `app.py` – the Streamlit app
- `requirements.txt` – Python dependencies
- `README.md` – this file
""".strip()

    # Try to read our own source as app.py content
    try:
        with open(__file__, "r", encoding="utf-8") as f:
            app_code = f.read()
    except Exception:
        app_code = st.session_state.get("_app_source_fallback", "")

    def build_repo_zip(app_py: str, reqs: str, readme: str) -> bytes:
        mem = io.BytesIO()
        with zipfile.ZipFile(mem, mode="w", compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr("app.py", app_py)
            z.writestr("requirements.txt", reqs)
            z.writestr("README.md", readme)
        return mem.getvalue()

    repo_zip_bytes = build_repo_zip(app_code, REQS, README)

    st.download_button(
        label="Download repo.zip (app.py + requirements + README)",
        data=repo_zip_bytes,
        file_name="cell_therapy_capacity_modeler_repo.zip",
        mime="application/zip",
    )

# -------------------------
# Footer / Quick tips
# -------------------------

st.markdown("""
---
**Tips**
- Increase **incubators** or reduce **shelves per lot** to test incubation constraints.
- Increase **available operators** or reduce **operators per session** to test staffing constraints.
- In **Dedicated**, increase **rooms** to permit more concurrent lots; in **Ballroom**, rooms influence daily session capacity via the overlap setting.
- Use a faster **start cadence** or larger **batch size** to explore campaign clustering; the model will block starts that violate future-day capacity.

**Deploy**
- Ensure `requirements.txt` contains:
```
streamlit>=1.34
pandas>=2.0
numpy>=1.26
plotly>=5.20
openpyxl>=3.1
```
- Run locally with `streamlit run app.py` or push the ZIP contents to a GitHub repo and deploy on Streamlit Cloud.
""")
