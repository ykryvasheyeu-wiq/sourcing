"""Local Streamlit front-end for the order sourcing simulator.  Run:  streamlit run app.py"""
import streamlit as st

import plots
from sim import SimConfig, StoreSpec, generate_orders, run_simulation, summarise

st.set_page_config(page_title="Order sourcing simulator, v2", layout="wide")
st.markdown(
    """<style>
    .block-container { padding-top: 2.5rem; }
    h1 { font-size: 1.7rem !important; padding: 0 0 0.5rem 0 !important; }
    </style>""",
    unsafe_allow_html=True,
)
st.title("Order sourcing simulator")


# ---------------- sidebar: configuration ----------------
with st.sidebar.form("config"):
    st.header("Configuration")

    st.markdown("**Simulation space**")
    c1, c2 = st.columns(2)
    x_max = c1.number_input("width (km)", 1.0, 1000.0, 20.0, 1.0)
    y_max = c2.number_input("height (km)", 1.0, 1000.0, 10.0, 1.0)
    n_cols = c1.number_input("grid columns", 1, 200, 40, 1)
    n_rows = c2.number_input("grid rows", 1, 200, 20, 1)

    st.markdown("**Costs settings**")
    w_distance = st.columns(2)[0].number_input("distance weight", 0.0, 1000.0, 1.0, 0.1)
    w_fulfilment = st.columns(2)[0].number_input("fulfilment weight", 0.0, 1000.0, 1.0, 0.1)
    c1, c2 = st.columns(2)
    w_utilisation = c1.number_input("utilisation weight", 0.0, 1000.0, 0.0, 0.1)
    util_steepness = c2.number_input("util. steepness", 0.0, 50.0, 10.0, 0.5)
    catchment_bonus = st.columns(2)[0].number_input("catchment bonus", 0.0, 1000.0, 0.0, 0.5)

    st.markdown("**Store A**")
    a = dict(x=5.0, y=5.0, capacity=15000, fixed_cost=10, pick_rate_per_hour=200, hourly_cost=0,
             distance_fixed_cost=10.0, distance_cost_per_km=0.2)
    ca1, ca2 = st.columns(2)
    a_x = ca1.number_input("A: X", 0.0, 1000.0, a["x"], 0.5)
    a_y = ca2.number_input("A: Y", 0.0, 1000.0, a["y"], 0.5)
    a_cap = ca1.number_input("A: Capacity (picking min)", 1, 10_000_000, a["capacity"], 100)
    a_fixed = ca2.number_input("A: Fixed cost", 0.0, 1e6, float(a["fixed_cost"]), 1.0)
    a_rate = ca1.number_input("A: Pick rate (units/h)", 1.0, 1e6, float(a["pick_rate_per_hour"]), 5.0)
    a_hourly = ca2.number_input("A: Hourly cost", 0.0, 1e6, float(a["hourly_cost"]), 1.0)
    a_dist_fixed = ca1.number_input("A: Delivery fixed cost", 0.0, 1e6, float(a["distance_fixed_cost"]), 1.0)
    a_dist_km = ca2.number_input("A: Delivery cost per km", 0.0, 1e6, float(a["distance_cost_per_km"]), 0.05)

    st.markdown("**Store B**")
    b = dict(x=15.0, y=5.0, capacity=15000, fixed_cost=10, pick_rate_per_hour=200, hourly_cost=0,
             distance_fixed_cost=10.0, distance_cost_per_km=0.2)
    cb1, cb2 = st.columns(2)
    b_x = cb1.number_input("B: X", 0.0, 1000.0, b["x"], 0.5)
    b_y = cb2.number_input("B: Y", 0.0, 1000.0, b["y"], 0.5)
    b_cap = cb1.number_input("B: Capacity (picking min)", 1, 10_000_000, b["capacity"], 100)
    b_fixed = cb2.number_input("B: Fixed cost", 0.0, 1e6, float(b["fixed_cost"]), 1.0)
    b_rate = cb1.number_input("B: Pick rate (units/h)", 1.0, 1e6, float(b["pick_rate_per_hour"]), 5.0)
    b_hourly = cb2.number_input("B: Hourly cost", 0.0, 1e6, float(b["hourly_cost"]), 1.0)
    b_dist_fixed = cb1.number_input("B: Delivery fixed cost", 0.0, 1e6, float(b["distance_fixed_cost"]), 1.0)
    b_dist_km = cb2.number_input("B: Delivery cost per km", 0.0, 1e6, float(b["distance_cost_per_km"]), 0.05)

    st.markdown("**Catchment**")
    boundary_x = st.columns(2)[0].number_input("boundary position (X)", 0.0, 1000.0, 10.0, 0.5)

    st.markdown("**Orders**")
    c1, c2 = st.columns(2)
    n_orders = c1.number_input("number of orders", 1, 100_000, 2000, 100)
    seed = c2.number_input("random seed", 0, 2**31 - 1, 42, 1)

    run = st.form_submit_button("Run simulation", type="primary")


def build_config() -> SimConfig:
    stores = [
        StoreSpec("A", x=a_x, y=a_y, capacity=a_cap, fixed_cost=a_fixed,
                  pick_rate_per_hour=a_rate, hourly_cost=a_hourly,
                  distance_fixed_cost=a_dist_fixed, distance_cost_per_km=a_dist_km),
        StoreSpec("B", x=b_x, y=b_y, capacity=b_cap, fixed_cost=b_fixed,
                  pick_rate_per_hour=b_rate, hourly_cost=b_hourly,
                  distance_fixed_cost=b_dist_fixed, distance_cost_per_km=b_dist_km),
    ]
    return SimConfig(x_max=x_max, y_max=y_max, n_cols=int(n_cols), n_rows=int(n_rows),
                     n_orders=int(n_orders), seed=int(seed),
                     w_distance=w_distance, w_fulfilment=w_fulfilment, w_utilisation=w_utilisation,
                     util_steepness=util_steepness, catchment_bonus=catchment_bonus,
                     stores=stores, boundary_x=boundary_x)


def simulate(cfg: SimConfig):
    return run_simulation(cfg, generate_orders(cfg))


# run on first load and on every submit; keep the last good result if the new config is invalid
if run or "state" not in st.session_state:
    try:
        cfg = build_config()
        st.session_state["state"] = (cfg, simulate(cfg))
    except (ValueError, TypeError) as e:
        st.error(f"Invalid configuration: {e}")

if "state" not in st.session_state:
    st.stop()

cfg, results = st.session_state["state"]
summary = summarise(results, cfg)

# ---------------- headline numbers ----------------
m1, m2, m3 = st.columns(3)
m1.metric("Orders", summary["n_orders"])
m2.metric("Rejected", summary["n_rejected"])
m3.metric("First rejection (h to cutoff)",
          "-" if summary["first_rejection_h"] is None else f"{summary['first_rejection_h']:.1f}")

if summary["n_rejected"]:
    st.warning(f"{summary['n_rejected']} orders REJECTED (no store has enough picking capacity left). "
               "Consider raising capacity or adjusting weights.")

# ---------------- plots ----------------
tab_map, tab_load, tab_mix, tab_cost, tab_replay = st.tabs(
    ["Allocation map", "Load and costs", "Cell shares", "Distributions", "Replay"])

# 2D map figures have a fixed size matching the domain aspect ratio (no blank padding around the domain)
with tab_map:
    st.plotly_chart(plots.fig_allocation_map(results, cfg), use_container_width=False)

with tab_load:
    st.plotly_chart(plots.fig_load_over_time(results, cfg), use_container_width=True)
    st.plotly_chart(plots.fig_cost_breakdown(results, cfg), use_container_width=True)

with tab_mix:
    st.plotly_chart(plots.fig_cell_shares(results, cfg), use_container_width=False)

with tab_cost:
    st.plotly_chart(plots.fig_distance_distributions(results, cfg), use_container_width=True)
    st.plotly_chart(plots.fig_order_size_distributions(results, cfg), use_container_width=True)

with tab_replay:
    st.plotly_chart(plots.fig_replay(results, cfg), use_container_width=False)

# ---------------- per-store summary ----------------
st.subheader("Per-store summary")
st.dataframe(summary["per_store"], use_container_width=True)
