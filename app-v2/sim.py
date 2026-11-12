"""Order sourcing simulator: config, order generation, cost terms and the online greedy engine."""
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import nbinom


@dataclass
class StoreSpec:
    name: str
    x: float                      # store x-coordinate (same units as x_max)
    y: float                      # store y-coordinate
    capacity: float               # HARD upper bound on cumulative picking minutes the store can take
    fixed_cost: float             # fixed cost per order (handover, loading, staging, etc.)
    pick_rate_per_hour: float     # units picked per hour
    hourly_cost: float            # cost per hour of picking
    distance_fixed_cost: float = 10.0   # fixed delivery cost per order
    distance_cost_per_km: float = 0.2   # delivery cost per km

    def __post_init__(self):
        if self.pick_rate_per_hour <= 0:
            raise ValueError(f"Store {self.name}: pick_rate_per_hour must be positive, got {self.pick_rate_per_hour}.")

    def fulfilment_cost(self, order) -> float:
        """Fulfilment cost of `order` at this store: fixed cost + picking time x hourly cost."""
        return self.fixed_cost + self.hourly_cost * order.units / self.pick_rate_per_hour

    def picking_minutes(self, units: float) -> float:
        """Picking minutes needed at this store for an order of `units` units."""
        return 60.0 * units / self.pick_rate_per_hour

    def distance_cost(self, dist: float) -> float:
        """Delivery cost over `dist` km from this store: fixed cost + cost per km x distance."""
        return self.distance_fixed_cost + self.distance_cost_per_km * dist


def default_stores() -> list:
    return [
        StoreSpec("A", x=5.0, y=5.0, capacity=15000, fixed_cost=10, pick_rate_per_hour=200, hourly_cost=0),
        StoreSpec("B", x=15.0, y=5.0, capacity=15000, fixed_cost=10, pick_rate_per_hour=200, hourly_cost=0),
    ]


DEFAULT_ARRIVAL_KNOTS = (
    (-168.0, 0.00),
    (-144.0, 0.02),
    (-96.0, 0.08),
    (-48.0, 0.25),   # T-48h
    (-24.0, 0.50),   # T-24h
    (-12.0, 0.88),   # T-12h
    (-6.0, 0.97),    # T-6h
    (0.0, 1.00),     # cutoff
)


@dataclass
class SimConfig:
    # geometry
    x_max: float = 20.0           # in km
    y_max: float = 10.0
    n_cols: int = 40              # cells along x
    n_rows: int = 20              # cells along y

    # orders
    n_orders: int = 2000
    seed: int = 42

    horizon_h: float = 168.0      # orders arrive in [-horizon_h, 0], 0 = cutoff

    # piecewise-linear cumulative arrival curve: (hours relative to cutoff, cumulative share)
    arrival_knots: tuple = DEFAULT_ARRIVAL_KNOTS

    # cost weights
    w_distance: float = 1.0       # cost per distance unit (delivery)
    w_fulfilment: float = 1.0     # multiplier on the store fulfilment cost
    w_utilisation: float = 0.0    # scale of the utilisation penalty

    util_steepness: float = 10.0   # slope of the linear utilisation penalty C = w_utilisation * util_steepness * gap

    catchment_bonus: float = 0.0  # reward (negative cost) for the store owning the cell

    stores: list = field(default_factory=default_stores)

    boundary_x: float = 10.0      # x of the vertical line splitting the catchments (between the stores)

    @property
    def cell_w(self) -> float:
        return self.x_max / self.n_cols

    @property
    def cell_h(self) -> float:
        return self.y_max / self.n_rows

    def store_xy(self, s: StoreSpec) -> tuple:
        return (s.x, s.y)

    def __post_init__(self):
        if self.n_cols < 1 or self.n_rows < 1:
            raise ValueError("n_cols and n_rows must be at least 1.")
        if self.n_orders < 1:
            raise ValueError("n_orders must be at least 1.")
        self.validate_arrival_knots()
        self.validate_stores()
        self.validate_boundary(self.boundary_x)

    def validate_arrival_knots(self) -> None:
        ts, fs = zip(*self.arrival_knots)
        if ts[0] != -self.horizon_h or ts[-1] != 0:
            raise ValueError(f"arrival_knots must start at t = -{self.horizon_h} and end at t = 0 (cutoff).")
        if fs[0] != 0 or fs[-1] != 1:
            raise ValueError("arrival_knots CDF must start at 0 and end at 1.")
        if any(b <= a for a, b in zip(ts, ts[1:])) or any(b <= a for a, b in zip(fs, fs[1:])):
            raise ValueError("arrival_knots times and CDF values must be strictly increasing.")

    def validate_stores(self) -> None:
        for s in self.stores:
            if not (0 <= s.x <= self.x_max and 0 <= s.y <= self.y_max):
                raise ValueError(
                    f"Store {s.name} at ({s.x}, {s.y}) lies outside the simulation space "
                    f"[0, {self.x_max}] x [0, {self.y_max}].")
            if s.capacity <= 0:
                raise ValueError(f"Store {s.name}: capacity must be positive.")

    def validate_boundary(self, boundary_x) -> None:
        """Raise if boundary_x is not a finite number strictly between the two stores' x-coordinates."""
        if len(self.stores) != 2:
            raise ValueError(f"Boundary-based catchment requires exactly 2 stores, got {len(self.stores)}.")
        bx = float(boundary_x)
        if not math.isfinite(bx):
            raise ValueError(f"boundary_x must be finite, got {bx}.")

        (xa, _), (xb, _) = (self.store_xy(s) for s in self.stores)
        if xa == xb:
            raise ValueError(f"Stores {self.stores[0].name} and {self.stores[1].name} share x={xa}; "
                             "a vertical boundary cannot separate them.")
        lo, hi = sorted((xa, xb))
        if not lo < bx < hi:
            raise ValueError(
                f"boundary_x={bx} must lie strictly between the store x-coordinates "
                f"x_{self.stores[0].name}={xa} and x_{self.stores[1].name}={xb} "
                f"(valid range: ({lo}, {hi})).")


def compute_catchment(cfg: SimConfig, boundary_x: float = None) -> np.ndarray:
    """(n_rows, n_cols) array: index of the store owning each cell.
    A cell belongs to the store on the same side of x = boundary_x as the cell's centre;
    a centre exactly on the line belongs to the LEFT side."""
    if boundary_x is None:
        boundary_x = cfg.boundary_x
    cfg.validate_boundary(boundary_x)

    eps = 1e-9
    cx = (np.arange(cfg.n_cols) + 0.5) * cfg.cell_w
    cell_left = cx <= boundary_x + eps
    store_left = [cfg.store_xy(s)[0] <= boundary_x + eps for s in cfg.stores]
    assert sorted(store_left) == [False, True], "stores must be on opposite sides of the boundary"

    owner_by_col = np.where(cell_left, store_left.index(True), store_left.index(False))
    return np.tile(owner_by_col, (cfg.n_rows, 1))


def expected_cdf(t_hours, cfg: SimConfig):
    """Cumulative share of orders expected by time t (piecewise linear)."""
    knots_t, knots_f = zip(*cfg.arrival_knots)
    return np.interp(t_hours, knots_t, knots_f)


def sample_arrival_times(rng, cfg: SimConfig) -> np.ndarray:
    knots_t, knots_f = zip(*cfg.arrival_knots)
    u = rng.random(cfg.n_orders)
    return np.interp(u, knots_f, knots_t)


def sample_positions(rng, cfg: SimConfig):
    x = rng.uniform(0.0, cfg.x_max, cfg.n_orders)
    y = rng.uniform(0.0, cfg.y_max, cfg.n_orders)
    return x, y


def sample_order_sizes(rng, cfg: SimConfig) -> np.ndarray:
    """PLACEHOLDER distribution (negative binomial, ~40 units mean). Uses the seeded rng."""
    r, p = 2.05, 0.0385
    return nbinom.rvs(n=r, p=p, size=cfg.n_orders, random_state=rng) + 1


def generate_orders(cfg: SimConfig) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed)
    t = sample_arrival_times(rng, cfg)
    x, y = sample_positions(rng, cfg)
    units = sample_order_sizes(rng, cfg)
    col = np.clip((x // cfg.cell_w).astype(int), 0, cfg.n_cols - 1)
    row = np.clip((y // cfg.cell_h).astype(int), 0, cfg.n_rows - 1)
    orders = pd.DataFrame({"t_hours": t, "x": x, "y": y, "col": col, "row": row, "units": units})
    orders = orders.sort_values("t_hours").reset_index(drop=True)
    orders.index.name = "order_id"
    return orders


def evaluate_store(order, k: int, loads, cfg: SimConfig, catchment: np.ndarray) -> dict:
    """Cost of allocating `order` to store k, given the current loads (cumulative picking minutes)."""
    s = cfg.stores[k]
    sx, sy = cfg.store_xy(s)

    dist = math.hypot(order.x - sx, order.y - sy)
    c_dist = cfg.w_distance * s.distance_cost(dist)

    c_ful = cfg.w_fulfilment * s.fulfilment_cost(order)

    # utilisation: load in picking minutes (after this order) vs expected cumulative load at time t
    minutes = s.picking_minutes(order.units)
    load_after = loads[k] + minutes
    expected_load = s.capacity * float(expected_cdf(order.t_hours, cfg))
    gap = (load_after - expected_load) / s.capacity
    # c_util = cfg.w_utilisation * math.exp(cfg.util_steepness * gap)
    c_util = cfg.w_utilisation * cfg.util_steepness * gap

    c_catch = -cfg.catchment_bonus if catchment[order.row, order.col] == k else 0.0

    terms = {"distance": c_dist, "fulfilment": c_ful, "utilisation": c_util, "catchment": c_catch}
    return {**terms, "total": sum(terms.values()), "distance_km": dist, "minutes": minutes}


def run_simulation(cfg: SimConfig, orders: pd.DataFrame = None) -> pd.DataFrame:
    """Online greedy allocation: each order is evaluated once, at placement time.
    Load is cumulative picking minutes. A store is excluded if the order's picking minutes at that store
    would push its load above capacity; if no store can take the order it is rejected."""
    if orders is None:
        orders = generate_orders(cfg)
    catchment = compute_catchment(cfg)
    n_s = len(cfg.stores)
    names = [s.name for s in cfg.stores]
    loads = [0.0] * n_s
    records = []
    # separate seeded stream for tie-breaks, so it does not alter the generated orders
    tie_rng = np.random.default_rng([cfg.seed, 1])

    for o in orders.itertuples():
        evals = [evaluate_store(o, k, loads, cfg, catchment) for k in range(n_s)]
        feasible = [k for k in range(n_s) if loads[k] + evals[k]["minutes"] <= cfg.stores[k].capacity]

        rec = {"order_id": o.Index}
        for k in range(n_s):
            rec[f"minutes_{names[k]}"] = evals[k]["minutes"]
            rec[f"distance_{names[k]}"] = evals[k]["distance_km"]
            rec[f"cost_distance_{names[k]}"] = evals[k]["distance"]
            rec[f"cost_fulfilment_{names[k]}"] = evals[k]["fulfilment"]
            rec[f"cost_utilisation_{names[k]}"] = evals[k]["utilisation"]
            rec[f"total_{names[k]}"] = evals[k]["total"] if k in feasible else np.nan

        if not feasible:
            rec.update(store_idx=-1, store="REJECTED", rejected=True)
        else:
            min_cost = min(evals[k]["total"] for k in feasible)
            tied = [k for k in feasible if evals[k]["total"] == min_cost]
            best = tied[0] if len(tied) == 1 else int(tie_rng.choice(tied))
            loads[best] += evals[best]["minutes"]
            e = evals[best]
            rec.update(store_idx=best, store=names[best], rejected=False, picking_minutes=e["minutes"],
                       distance_km=e["distance_km"], cost_distance=e["distance"],
                       cost_fulfilment=e["fulfilment"], cost_utilisation=e["utilisation"],
                       cost_catchment=e["catchment"], cost_total=e["total"])

        for k in range(n_s):
            rec[f"load_{names[k]}"] = loads[k]
        records.append(rec)

    res = pd.DataFrame(records).set_index("order_id")
    return orders.join(res)


def summarise(results: pd.DataFrame, cfg: SimConfig) -> dict:
    """Headline numbers: rejection count, per-store table, first rejection time."""
    ok = results[~results["rejected"]]
    per_store = ok.groupby("store").agg(
        orders=("store", "size"), mean_dist=("distance_km", "mean"), mean_cost=("cost_total", "mean"))
    per_store = per_store.reindex([s.name for s in cfg.stores])
    per_store["final_load_min"] = [results[f"load_{s.name}"].iloc[-1] for s in cfg.stores]
    per_store["capacity_min"] = [s.capacity for s in cfg.stores]
    rej = results[results["rejected"]]
    return {
        "n_orders": len(results),
        "n_rejected": len(rej),
        "first_rejection_h": float(rej["t_hours"].iloc[0]) if len(rej) else None,
        "per_store": per_store.round(2),
    }
