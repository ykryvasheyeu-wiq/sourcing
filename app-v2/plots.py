"""Plotly figure builders for the sourcing simulator. Every function returns a Figure (nothing is shown)."""
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sim import SimConfig, compute_catchment, expected_cdf

COLORS = {"A": "royalblue", "B": "crimson"}

COST_TERMS = {
    "cost_distance": "distance",
    "cost_fulfilment": "fulfilment",
    "cost_utilisation": "utilisation",
    "cost_catchment": "catchment",
}
TERM_COLORS = {"cost_distance": "#1f77b4", "cost_fulfilment": "#ff7f0e",
               "cost_utilisation": "#2ca02c", "cost_catchment": "#9467bd"}


# ---------- helpers ----------

def add_grid_outline(fig, cfg: SimConfig, row=None, col=None,
                     color="lightgray", width=0.6, layer="below"):
    kw = dict(type="line", layer=layer, line=dict(color=color, width=width))
    if row is not None:
        kw.update(row=row, col=col)
    for i in range(cfg.n_cols + 1):
        x = i * cfg.cell_w
        fig.add_shape(x0=x, x1=x, y0=0, y1=cfg.y_max, **kw)
    for j in range(cfg.n_rows + 1):
        y = j * cfg.cell_h
        fig.add_shape(x0=0, x1=cfg.x_max, y0=y, y1=y, **kw)


def add_boundary_line(fig, cfg: SimConfig, row=None, col=None,
                      color="black", width=1.5, dash="dash"):
    kw = dict(type="line", layer="above", line=dict(color=color, width=width, dash=dash))
    if row is not None:
        kw.update(row=row, col=col)
    fig.add_shape(x0=cfg.boundary_x, x1=cfg.boundary_x, y0=0, y1=cfg.y_max, **kw)


def dot_sizes(units, max_units, min_size=1.5, max_size=6):
    units = np.asarray(units, dtype=float)
    frac = np.log(np.maximum(units, 1.0)) / math.log(max(max_units, 2))
    return min_size + (max_size - min_size) * np.clip(frac, 0.0, 1.0)


def order_hover_data(sub: pd.DataFrame, cfg: SimConfig) -> np.ndarray:
    cols = ["units", "t_hours"]
    for s in cfg.stores:
        cols += [f"distance_{s.name}", f"cost_distance_{s.name}", f"cost_fulfilment_{s.name}",
                 f"cost_utilisation_{s.name}", f"total_{s.name}"]
    return sub[cols].to_numpy()


def order_hover(name: str, cfg: SimConfig) -> str:
    text = ("units: %{customdata[0]:.0f}<br>t = %{customdata[1]:.0f} h<br>"
            "x = %{x:.1f}, y = %{y:.1f}")
    for i, s in enumerate(cfg.stores):
        j = 2 + 5 * i
        text += (f"<br><b>{s.name}</b>: dist %{{customdata[{j}]:.1f}}"
                 f" | dist cost %{{customdata[{j + 1}]:.2f}}"
                 f" | fulfil cost %{{customdata[{j + 2}]:.2f}}"
                 f" | util cost %{{customdata[{j + 3}]:.2f}}"
                 f" | total %{{customdata[{j + 4}]:.2f}}")
    return text + "<extra>" + name + "</extra>"


def _store_markers(fig, cfg: SimConfig, row=None, col=None, text_color=None):
    for s in cfg.stores:
        sx, sy = cfg.store_xy(s)
        kw = dict(textfont=dict(color=text_color, size=14)) if text_color else {}
        tr = go.Scatter(x=[sx], y=[sy], mode="markers+text", text=[s.name],
                        textposition="top center", showlegend=False, hoverinfo="skip",
                        marker=dict(size=16, symbol="star", color="gold",
                                    line=dict(width=1, color="black")), **kw)
        if row is None:
            fig.add_trace(tr)
        else:
            fig.add_trace(tr, row=row, col=col)


def _groups(results: pd.DataFrame, cfg: SimConfig):
    groups = [(s.name, COLORS.get(s.name, "gray"), results["store"] == s.name) for s in cfg.stores]
    groups.append(("REJECTED", "black", results["rejected"]))
    return groups


# ---------- plots ----------

def fig_allocation_map(results: pd.DataFrame, cfg: SimConfig, show_catchment: bool = True) -> go.Figure:
    fig = go.Figure()
    max_units = results["units"].max()

    if show_catchment:
        catchment = compute_catchment(cfg)
        cx = (np.arange(cfg.n_cols) + 0.5) * cfg.cell_w
        cy = (np.arange(cfg.n_rows) + 0.5) * cfg.cell_h
        fig.add_trace(go.Heatmap(x=cx, y=cy, z=catchment, showscale=False, zmin=0, zmax=1,
                                 colorscale=[[0, "rgba(65,105,225,0.03)"], [1, "rgba(220,20,60,0.03)"]],
                                 hoverinfo="skip", name="catchment"))

    for s in cfg.stores:
        sub = results[results["store"] == s.name]
        fig.add_trace(go.Scattergl(x=sub["x"], y=sub["y"], mode="markers",
                                   marker=dict(size=dot_sizes(sub["units"], max_units),
                                               color=COLORS.get(s.name, "gray"), opacity=0.6),
                                   customdata=order_hover_data(sub, cfg),
                                   hovertemplate=order_hover(s.name, cfg),
                                   name=f"{s.name} ({len(sub)})"))

    rej = results[results["rejected"]]
    if len(rej):
        fig.add_trace(go.Scattergl(x=rej["x"], y=rej["y"], mode="markers",
                                   marker=dict(size=dot_sizes(rej["units"], max_units),
                                               color="black", symbol="x"),
                                   customdata=order_hover_data(rej, cfg),
                                   hovertemplate=order_hover("REJECTED", cfg),
                                   name=f"REJECTED ({len(rej)})"))

    _store_markers(fig, cfg)
    add_grid_outline(fig, cfg)
    add_boundary_line(fig, cfg)

    fig.update_xaxes(title_text="x", range=[0, cfg.x_max], showgrid=False, constrain="domain")
    fig.update_yaxes(title_text="y", range=[0, cfg.y_max], scaleanchor="x", showgrid=False,
                     constrain="domain")
    fig.update_layout(title="Orders by allocated store", height=600, width=1000,
                      template="plotly_white")
    return fig


def cell_stats(results: pd.DataFrame, cfg: SimConfig):
    ok = results[~results["rejected"]]
    g = ok.groupby(["row", "col"]).agg(n=("store_idx", "size"),
                                       share_first=("store_idx", lambda s: (s == 0).mean()))
    n = np.zeros((cfg.n_rows, cfg.n_cols))
    share = np.full((cfg.n_rows, cfg.n_cols), np.nan)
    idx = g.index.to_frame(index=False)
    n[idx["row"], idx["col"]] = g["n"].values
    share[idx["row"], idx["col"]] = g["share_first"].values
    return n, share


def fig_cell_shares(results: pd.DataFrame, cfg: SimConfig) -> go.Figure:
    n, share = cell_stats(results, cfg)
    mixing = 1 - np.abs(2 * share - 1)
    n_first = np.nan_to_num(share * n)
    custom = np.dstack([n, n_first])
    cx = (np.arange(cfg.n_cols) + 0.5) * cfg.cell_w
    cy = (np.arange(cfg.n_rows) + 0.5) * cfg.cell_h
    first = cfg.stores[0].name

    hover_share = ("cell centre: x=%{x:.1f}, y=%{y:.1f}<br>"
                   "orders in cell: %{customdata[0]:.0f}<br>"
                   "allocated to " + first + ": %{customdata[1]:.0f} (%{z:.0%})<extra></extra>")
    hover_mixing = ("cell centre: x=%{x:.1f}, y=%{y:.1f}<br>"
                    "orders in cell: %{customdata[0]:.0f}<br>"
                    "mixing: %{z:.2f}<extra></extra>")

    fig = make_subplots(rows=2, cols=1, vertical_spacing=0.12,
                        subplot_titles=(f"Share of orders allocated to {first} (blue) vs the other (red)",
                                        "Mixing (1 = 50/50, 0 = pure)"))
    fig.add_trace(go.Heatmap(x=cx, y=cy, z=share, zmin=0, zmax=1, colorscale="RdBu",
                             customdata=custom,
                             colorbar=dict(x=1.02, y=0.78, len=0.4, title=f"{first} share"),
                             hovertemplate=hover_share), row=1, col=1)
    fig.add_trace(go.Heatmap(x=cx, y=cy, z=mixing, zmin=0, zmax=1, colorscale="Viridis",
                             customdata=custom,
                             colorbar=dict(x=1.02, y=0.22, len=0.4, title="mixing"),
                             hovertemplate=hover_mixing), row=2, col=1)
    for r in (1, 2):
        _store_markers(fig, cfg, row=r, col=1, text_color="yellow")
        add_grid_outline(fig, cfg, row=r, col=1, color="rgba(210,210,210,0.6)", layer="above")
        add_boundary_line(fig, cfg, row=r, col=1, color="white")

    fig.update_xaxes(range=[0, cfg.x_max], title_text="x", constrain="domain")
    fig.update_yaxes(range=[0, cfg.y_max], title_text="y", constrain="domain")
    fig.update_yaxes(scaleanchor="x", row=1, col=1)
    fig.update_yaxes(scaleanchor="x2", row=2, col=1)
    fig.update_layout(height=1100, width=900, template="plotly_white")
    return fig


def fig_load_over_time(results: pd.DataFrame, cfg: SimConfig) -> go.Figure:
    n_s = len(cfg.stores)
    fig = make_subplots(rows=1, cols=n_s, shared_yaxes=True, horizontal_spacing=0.05,
                        subplot_titles=[f"Store {s.name}" for s in cfg.stores])
    t = results["t_hours"].to_numpy()
    tt = np.linspace(-cfg.horizon_h, 0, 200)

    for i, s in enumerate(cfg.stores, start=1):
        color = COLORS.get(s.name, "gray")
        load = results[f"load_{s.name}"].to_numpy()
        x_act = np.concatenate([[-cfg.horizon_h], t, [0.0]])
        y_act = np.concatenate([[0.0], load, [load[-1]]])
        grp = dict(legendgroup=s.name, legendgrouptitle_text=f"Store {s.name}")
        fig.add_trace(go.Scatter(x=x_act, y=y_act, mode="lines",
                                 line=dict(color=color, width=2, shape="hv"),
                                 name="actual load", **grp), row=1, col=i)
        fig.add_trace(go.Scatter(x=tt, y=s.capacity * expected_cdf(tt, cfg), mode="lines",
                                 line=dict(color=color, dash="dot"),
                                 name="expected (capacity x CDF)", **grp), row=1, col=i)
        fig.add_trace(go.Scatter(x=[-cfg.horizon_h, 0], y=[s.capacity] * 2, mode="lines",
                                 line=dict(color=color, dash="dash"),
                                 name="capacity limit", **grp), row=1, col=i)
        fig.update_xaxes(title_text="hours to cutoff", range=[-cfg.horizon_h, 0], row=1, col=i)

    max_cap = max(s.capacity for s in cfg.stores)
    fig.update_yaxes(range=[0, max_cap * 1.05], title_text="load (picking min)", row=1, col=1)
    fig.update_layout(height=450, legend=dict(tracegroupgap=30), template="plotly_white",
                      title="Load over time vs capacity and expected load")
    return fig


def fig_cost_breakdown(results: pd.DataFrame, cfg: SimConfig) -> go.Figure:
    ok = results[~results["rejected"]]
    cols = list(COST_TERMS)
    by_store = ok.groupby("store")[cols].mean()

    fig = go.Figure()
    for col in cols:
        fig.add_trace(go.Bar(x=by_store.index, y=by_store[col], name=COST_TERMS[col],
                             marker_color=TERM_COLORS[col]))
    fig.update_layout(barmode="relative", title="Mean cost per order, by store",
                      xaxis_title="store", yaxis_title="mean cost per order",
                      height=450, template="plotly_white")
    return fig


def fig_distance_distributions(results: pd.DataFrame, cfg: SimConfig, bin_size: float = 0.5) -> go.Figure:
    ok = results[~results["rejected"]]
    fig = go.Figure()
    for s in cfg.stores:
        sub = ok[ok["store"] == s.name]
        fig.add_trace(go.Histogram(x=sub["distance_km"], xbins=dict(start=0, size=bin_size),
                                   name=f"{s.name} (n={len(sub)}, mean={sub['distance_km'].mean():.1f})",
                                   marker_color=COLORS.get(s.name, "gray"), opacity=0.55))
    fig.update_layout(barmode="overlay", title="Distance from order to allocated store",
                      xaxis_title="distance", yaxis_title="orders",
                      height=450, template="plotly_white")
    return fig


def fig_order_size_distributions(results: pd.DataFrame, cfg: SimConfig, bin_size: float = 5) -> go.Figure:
    fig = go.Figure()
    for name, color, mask in _groups(results, cfg):
        sub = results[mask]
        if sub.empty:
            continue
        fig.add_trace(go.Histogram(x=sub["units"], xbins=dict(start=0.5, size=bin_size),
                                   name=f"{name} ({len(sub)})", marker_color=color, opacity=0.55))
    stats = [f"median {s.name} {results.loc[results['store'] == s.name, 'units'].median():.1f}"
             for s in cfg.stores]
    if results["rejected"].any():
        stats.append(f"median rejected {results.loc[results['rejected'], 'units'].median():.1f}")
    stats.append(f"median overall {results['units'].median():.1f}")
    fig.update_layout(barmode="stack", title="Units per order (" + " | ".join(stats) + ")",
                      xaxis_title="units per order", yaxis_title="orders",
                      height=450, template="plotly_white")
    return fig


def fig_replay(results: pd.DataFrame, cfg: SimConfig, frame_hours: float = 4.0) -> go.Figure:
    """Animated replay: map of cumulative orders (top) + per-store load vs expected load (bottom)."""
    edges = np.arange(-cfg.horizon_h + frame_hours, frame_hours / 2, frame_hours)
    n_s = len(cfg.stores)
    groups = _groups(results, cfg)
    max_units = results["units"].max()
    tt = np.linspace(-cfg.horizon_h, 0, 200)
    max_cap = max(s.capacity for s in cfg.stores)

    def map_traces(t_end):
        out = []
        for name, color, mask in groups:
            sub = results[mask & (results["t_hours"] <= t_end)]
            out.append(go.Scatter(x=sub["x"], y=sub["y"], mode="markers", name=f"{name} ({len(sub)})",
                                  marker=dict(size=dot_sizes(sub["units"], max_units),
                                              color=color, opacity=0.6,
                                              symbol="x" if name == "REJECTED" else "circle"),
                                  customdata=order_hover_data(sub, cfg),
                                  hovertemplate=order_hover(name, cfg)))
        return out

    def load_trace(i, s, t_end):
        sub = results[results["t_hours"] <= t_end]
        load = sub[f"load_{s.name}"].to_numpy()
        x = np.concatenate([[-cfg.horizon_h], sub["t_hours"].to_numpy(), [t_end]])
        y = np.concatenate([[0.0], load, [load[-1] if len(load) else 0.0]])
        return go.Scatter(x=x, y=y, mode="lines", name="actual load",
                          line=dict(color=COLORS.get(s.name, "gray"), width=2, shape="hv"),
                          legendgroup="load", legendgrouptitle_text="Load panels",
                          showlegend=(i == 1))

    def title(t):
        return f"t = {t:.0f} h  (cutoff = 0)"

    fig = make_subplots(
        rows=2, cols=n_s, row_heights=[0.62, 0.38], vertical_spacing=0.1,
        specs=[[{"colspan": n_s}] + [None] * (n_s - 1), [{} for _ in range(n_s)]],
        subplot_titles=["Orders map"] + [f"Store {s.name}: load vs expected" for s in cfg.stores])

    for tr in map_traces(edges[0]):
        fig.add_trace(tr, row=1, col=1)
    dyn_idx = list(range(len(groups)))
    _store_markers(fig, cfg, row=1, col=1)

    for i, s in enumerate(cfg.stores, start=1):
        color = COLORS.get(s.name, "gray")
        fig.add_trace(go.Scatter(x=tt, y=s.capacity * expected_cdf(tt, cfg), mode="lines",
                                 line=dict(color=color, dash="dot"), name="expected (capacity x CDF)",
                                 legendgroup="load", showlegend=(i == 1)), row=2, col=i)
        fig.add_trace(go.Scatter(x=[-cfg.horizon_h, 0], y=[s.capacity] * 2, mode="lines",
                                 line=dict(color=color, dash="dash"), name="capacity limit",
                                 legendgroup="load", showlegend=(i == 1)), row=2, col=i)
        dyn_idx.append(len(fig.data))
        fig.add_trace(load_trace(i, s, edges[0]), row=2, col=i)

    fig.frames = [go.Frame(data=map_traces(t) + [load_trace(i, s, t) for i, s in enumerate(cfg.stores, start=1)],
                           traces=dyn_idx, name=f"{t:.0f}",
                           layout=go.Layout(title_text=title(t))) for t in edges]

    play = dict(label="Play", method="animate",
                args=[None, dict(frame=dict(duration=150, redraw=True), fromcurrent=True,
                                 transition=dict(duration=0))])
    pause = dict(label="Pause", method="animate",
                 args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False),
                                    transition=dict(duration=0))])
    steps = [dict(label=f.name, method="animate",
                  args=[[f.name], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                       transition=dict(duration=0))]) for f in fig.frames]

    add_grid_outline(fig, cfg, row=1, col=1)
    add_boundary_line(fig, cfg, row=1, col=1)

    fig.update_xaxes(range=[0, cfg.x_max], title_text="x", showgrid=False, constrain="domain",
                     row=1, col=1)
    fig.update_yaxes(range=[0, cfg.y_max], title_text="y", scaleanchor="x", showgrid=False,
                     constrain="domain", row=1, col=1)
    for i in range(1, n_s + 1):
        fig.update_xaxes(range=[-cfg.horizon_h, 0], title_text="hours to cutoff", row=2, col=i)
        fig.update_yaxes(range=[0, max_cap * 1.05], title_text="load (picking min)" if i == 1 else None,
                         row=2, col=i)

    fig.update_layout(
        template="plotly_white", title=title(edges[0]), height=950, width=1100,
        updatemenus=[dict(type="buttons", direction="left", x=0.1, y=-0.12, buttons=[play, pause])],
        sliders=[dict(active=0, steps=steps, x=0.15, len=0.85, y=-0.05,
                      currentvalue=dict(prefix="hours to cutoff: "))],
        margin=dict(l=70, r=190, t=90, b=130, autoexpand=False),
        legend=dict(x=1.02, y=1, xanchor="left", tracegroupgap=20),
    )
    return fig
