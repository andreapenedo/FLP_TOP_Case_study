"""
Centralized CHP multi-objective facility-location optimization.

The model optimizes the net annual cost (NAC, EUR/year) and annual carbon
footprint (CF, kg CO2-eq/year) for full utilization of two-phase olive
pomace in one CHP facility located at an olive oil cooperative.

A bi-objective MILP is solved using an epsilon-constraint algorithm with
lexicographic refinement: first minimize cost under a CF bound, then
minimize CF while retaining the optimal cost within a numerical tolerance.

It also computes fixed-location local Pareto fronts, classifies candidate
configurations as globally dominated or non-dominated, and exports the
payoff tables, biomass and steam flows, Pareto datasets, and PNG figures.

Inputs
------
- data/chp_data.json: cooperatives, clients, energy prices and process data.
- process_scale.NAC CHP surrogate: economic/process coefficients.
- process_scale.CF.chp_cf_system: environmental/process coefficients.
- Brightway project FLP_TOP_Case_study and its ecoinvent databases.

Outputs
-------
- results/chp/multiobjective: Excel, CSV and PNG results.

Notes
-----
- The original epsilon-constraint mathematical formulation is preserved.
- Brightway foreground database is recreated when environmental factors
  are computed. The project and LCIA method must exist locally.
- The economic process module name must match the actual project layout;
  see ECON_PARAM_MODULES.
- Run this file as a script; do not import it to retrieve optimization
  variables, since the optimization is executed in main().
"""

from __future__ import annotations

import json
import math
import sys
import importlib

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import scipy.stats
import scipy.stats.kde
import pandas as pd
import matplotlib.pyplot as plt
import pulp
import numba

if not hasattr(numba.types, "bool"):
    numba.types.bool = numba.types.bool_

import biobuilders as biob

np.set_printoptions(legacy=False)

import bw2calc as bc
import bw2data as bd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT / "code"))

from territorial_scale.transport import BaseDistance

# Project configuration
DATA_FILE = PROJECT_ROOT / "data" / "chp_data.json"
RESULTS_FOLDER = PROJECT_ROOT / "results" / "chp" / "multiobjective"

# The economic surrogate must come from the NAC process-scale model.
# The environmental surrogate must come from the CF process-scale model.
ECON_PARAM_MODULES = (
    "process_scale.NAC.chp_nac_system",
    "process_scale.NAC.chp_economic_system",
)
GWP_PARAM_MODULES = ("process_scale.CF.chp_cf_system",)

# Optional JSON exports, if your process-scale modules are unavailable.
ECON_PARAM_FILE = PROJECT_ROOT / "results" / "chp" / "NAC" / "param_adjust" / "chp_economic_params.json"
GWP_PROCESS_PARAM_FILE = PROJECT_ROOT / "results" / "chp" / "CF" / "param_adjust" / "chp_gwp_process_params.json"

N_PARETO_POINTS = 30
N_LOCATION_PARETO_POINTS = 12
DIST_MAX_KM = 2.0
BIOMASS_TRANSPORT_COST_EUR_PER_T_KM = 0.05
PIPELINE_CAPEX_EUR_PER_KM = 50_000.0
PIPELINE_LOSS_COST_EUR_PER_KWH_KM = 0.02
N_CAPEX_SEGMENTS = 30

# Numerical tolerances for the lexicographic second solve
COST_FIX_ABS_TOL = 1e-3
COST_FIX_REL_TOL = 1e-8
DOMINANCE_ABS_TOL = 1e-5

# Solver: "CBC"
SOLVER_NAME = "CBC"
SOLVER_MSG = False
SOLVER_TIME_LIMIT_S: Optional[int] = None
SOLVER_MIP_GAP: Optional[float] = None

# Brightway settings
BW_PROJECT = "FLP_TOP_Case_study"
ECOINVENT_DB = "ecoinvent-3.8-consequential"
BIOSPHERE_DB = "ecoinvent-3.8-biosphere"

GWP_METHOD = (
    "IPCC 2013",
    "climate change",
    "GWP 100a",
)

# Activity keys 
WATER_MARKET_KEY = "b3cbd051ea6d4cf58005c19765ac1408"
ASH_TREATMENT_KEY = "a63560c653c0cfc07ad6889ef5082110"
TRUCK_TRANSPORT_KEY = "759ff69a982a055fe123ea346ac0eda9"
PIPELINE_TRANSPORT_KEY = "8fb613dc5e5d9073f7634514a5ca39ef"
ELECTRICITY_MARKET_KEY = "ef278be894557ce2e0b45e68c4cd8104"
HEAT_MARKET_KEY = "57e49a002d4994bfac4aa48c7d3409a2"
FOREGROUND_DB = "chp_centralized_full_multiobjective_gwp_db"
FOREGROUND_CODE = "chp_centralized_full_multiobjective_gwp"

# Data classes
@dataclass(frozen=True)

class EnvironmentalFactors:
    gwp_chp_perkg: float
    gwp_truck_pertkm: float
    gwp_pipeline_pertkm: float
    gwp_electricity_perkwh: float
    gwp_heat_permJ: float
    ton_steam_per_kwh: float

@dataclass

class ModelBundle:
    model: pulp.LpProblem
    plants: List[str]
    clients: List[str]
    cap: Dict[str, float]
    oil: Dict[str, float]
    demand: Dict[str, float]
    dist_hp: Dict[Tuple[str, str], float]
    dist_pk: Dict[Tuple[str, str], float]
    transport_cost_bio: Dict[Tuple[str, str], float]
    steam_cost_fixed: Dict[Tuple[str, str], float]
    steam_cost_var: Dict[Tuple[str, str], float]
    y: Dict[str, pulp.LpVariable]
    x: Dict[Tuple[str, str], pulp.LpVariable]
    steam: Dict[Tuple[str, str], pulp.LpVariable]
    y_steam: Dict[Tuple[str, str], pulp.LpVariable]
    steam_waste: Dict[str, pulp.LpVariable]
    elec_sell: Dict[str, pulp.LpVariable]
    elec_buy: Dict[str, pulp.LpVariable]
    heat_buy: Dict[str, pulp.LpVariable]
    q: Dict[str, pulp.LpAffineExpression]
    e_prod: Dict[str, pulp.LpAffineExpression]
    h_prod: Dict[str, pulp.LpAffineExpression]
    d_elec: Dict[str, pulp.LpAffineExpression]
    d_heat: Dict[str, pulp.LpAffineExpression]
    capex_lin: Dict[str, pulp.LpAffineExpression]
    opex_lin: Dict[str, pulp.LpAffineExpression]
    economic_objective: pulp.LpAffineExpression
    gwp_objective: pulp.LpAffineExpression

# Basic utilities
def load_json(path: Path) -> Dict[str, Any]:

    if not path.exists():

        raise FileNotFoundError(

            f"Required file not found: {path}\n"
            "Create it using the export snippets supplied with the "
            "multi-objective script."

        )

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)

def load_process_params(modules: Tuple[str, ...], fallback_json: Path, label: str
) -> Dict[str, Any]:
    """
    Load exported process surrogate coefficients without inventing values.

    Prefer the current process-scale module's ``params_export``. If none
    exists, read a previously exported JSON. Missing inputs raise a clear
    exception rather than silently changing the optimization model.
    """
    errors = []
    for module_name in modules:
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name != module_name and not module_name.startswith(exc.name + "."):
                raise
            errors.append(str(exc))
            continue
        params = getattr(module, "params_export", None)
        if params is None:
            errors.append(f"{module_name} has no params_export")
            continue
        if not isinstance(params, Mapping):
            raise TypeError(f"{module_name}.params_export must be a mapping")
        print(f"Loaded {label} process parameters from {module_name}")
        return dict(params)
    if fallback_json.is_file():
        print(f"Loaded {label} process parameters from {fallback_json}")
        return load_json(fallback_json)
    raise FileNotFoundError(
        f"No {label} process parameters found. Checked modules {modules} "
        f"and JSON {fallback_json}. Details: {errors}. "
        "Set the correct process-scale module or provide the exported JSON."
    )

def as_float(mapping: Mapping[str, Any], key: str) -> float:

    if key not in mapping:
        raise KeyError(f"Missing parameter '{key}'")
    return float(mapping[key])

def clean(value: Optional[float], tol: float = 1e-7) -> float:

    if value is None or not math.isfinite(value):
        return 0.0
    return 0.0 if abs(value) < tol else float(value)

def set_objective(model: pulp.LpProblem, expression: pulp.LpAffineExpression) -> None:

    """Replace a PuLP objective without rebuilding all constraints"""

    model.sense = pulp.LpMinimize
    model.setObjective(expression)

def make_solver() -> pulp.LpSolver:

    name = SOLVER_NAME.strip().upper()

    if name == "CBC":

        kwargs: Dict[str, Any] = {"msg": SOLVER_MSG}

        if SOLVER_TIME_LIMIT_S is not None:
            kwargs["timeLimit"] = SOLVER_TIME_LIMIT_S

        if SOLVER_MIP_GAP is not None:
            kwargs["gapRel"] = SOLVER_MIP_GAP

        return pulp.PULP_CBC_CMD(**kwargs)

    if name == "GUROBI":

        options: List[Tuple[str, Any]] = []

        if SOLVER_MIP_GAP is not None:
            options.append(("MIPGap", SOLVER_MIP_GAP))

        kwargs = {"msg": SOLVER_MSG, "options": options}

        if SOLVER_TIME_LIMIT_S is not None:
            kwargs["timeLimit"] = SOLVER_TIME_LIMIT_S

        return pulp.GUROBI_CMD(**kwargs)

    raise ValueError("SOLVER_NAME must be 'CBC' or 'GUROBI'")

def solve_checked(model: pulp.LpProblem, solver: pulp.LpSolver, label: str) -> None:

    model.solve(solver)
    status = pulp.LpStatus[model.status]

    if status != "Optimal":
        raise RuntimeError(f"{label}: solver status is {status}, not Optimal")

# Brightway factors
def lca_score(activity: Any, amount: float, method: Tuple[str, ...]) -> float:
    lca = bc.LCA({activity: amount}, method)
    lca.lci()
    lca.lcia()

    return float(lca.score)

def find_biosphere_flow(
    database: bd.Database,
    name: str,
    categories: Tuple[str, ...],

) -> Any:

    matches = [

        flow
        for flow in database
        if flow.get("name") == name and tuple(flow.get("categories", ())) == categories
    ]

    if len(matches) != 1:

        raise RuntimeError(
            f"Expected one biosphere flow named '{name}' with categories "
            f"{categories}, found {len(matches)}"

        )

    return matches[0]

def calculate_environmental_factors(
    data: Mapping[str, Any],
    gwp_process_params: Mapping[str, Any],

) -> EnvironmentalFactors:

    """Create the foreground CHP activity and calculate scalar GWP factors"""

    bd.projects.set_current(BW_PROJECT)

    if ECOINVENT_DB not in bd.databases:
        raise RuntimeError(f"Brightway database not found: {ECOINVENT_DB}")

    if BIOSPHERE_DB not in bd.databases:
        raise RuntimeError(f"Brightway database not found: {BIOSPHERE_DB}")

    if GWP_METHOD not in bd.methods:
        raise RuntimeError(f"Brightway method not found: {GWP_METHOD}")

    ecoinvent = bd.Database(ECOINVENT_DB)
    biosphere = bd.Database(BIOSPHERE_DB)
    co2_uptake_perkg = as_float(gwp_process_params, "co2_uptake_perkg")
    water_perkg = as_float(gwp_process_params, "water_perkg")
    ash_perkg = as_float(gwp_process_params, "ash_perkg")
    so2_perkg = as_float(gwp_process_params, "so2_perkg")
    co2_perkg = as_float(gwp_process_params, "co2_perkg")
    co2_biogenic_uptake = find_biosphere_flow(

        biosphere,
        "Carbon dioxide, to soil or biomass stock",
        ("soil", "agricultural"),

    )

    co2_biogenic_emission = find_biosphere_flow(

        biosphere,
        "Carbon dioxide, from soil or biomass stock",
        ("air",),

    )

    so2_flow = find_biosphere_flow(biosphere, "Sulfur dioxide", ("air",))
    water_market = ecoinvent.get(WATER_MARKET_KEY)
    ash_treatment = ecoinvent.get(ASH_TREATMENT_KEY)

    if FOREGROUND_DB in bd.databases:
        bd.Database(FOREGROUND_DB).delete()

    foreground = bd.Database(FOREGROUND_DB)

    foreground.write(

        {

            (FOREGROUND_DB, FOREGROUND_CODE): {
                "name": "Olive pomace - CHP system for multi-objective model",
                "unit": "kg olive pomace treated",

                "exchanges": [

                    {
                        "input": (FOREGROUND_DB, FOREGROUND_CODE),
                        "amount": 1.0,
                        "type": "production",
                    },

                    {
                        "input": co2_biogenic_uptake.key,
                        "amount": co2_uptake_perkg,
                        "type": "biosphere",
                    },

                    {
                        "input": water_market.key,
                        "amount": water_perkg,
                        "type": "technosphere",
                    },

                    {
                        "input": ash_treatment.key,
                        "amount": ash_perkg,
                        "type": "technosphere",
                    },

                    {
                        "input": so2_flow.key,
                        "amount": so2_perkg,
                        "type": "biosphere",
                    },

                    {
                        "input": co2_biogenic_emission.key,
                        "amount": co2_perkg,
                        "type": "biosphere",
                    },
                ],
            }
        }
    )

    chp_activity = foreground.get(FOREGROUND_CODE)
    gwp_chp_perkg = lca_score(chp_activity, 1.0, GWP_METHOD)
    truck_transport = ecoinvent.get(TRUCK_TRANSPORT_KEY)
    pipeline_transport = ecoinvent.get(PIPELINE_TRANSPORT_KEY)
    electricity_market = ecoinvent.get(ELECTRICITY_MARKET_KEY)
    heat_market = ecoinvent.get(HEAT_MARKET_KEY)
    gwp_truck_pertkm = lca_score(truck_transport, 1.0, GWP_METHOD)
    gwp_pipeline_pertkm = lca_score(pipeline_transport, 1.0, GWP_METHOD)
    gwp_electricity_perkwh = lca_score(electricity_market, 1.0, GWP_METHOD)
    gwp_heat_permJ = lca_score(heat_market, 1.0, GWP_METHOD)
    b101 = data["unit_operations"]["B-101"]
    delta_h = float(b101["h_steam"]) - float(b101["h_water"])

    if delta_h <= 0:
        raise ValueError("h_steam must be greater than h_water")

    ton_steam_per_kwh = 3600.0 / delta_h / 1000.0

    return EnvironmentalFactors(
        gwp_chp_perkg=gwp_chp_perkg,
        gwp_truck_pertkm=gwp_truck_pertkm,
        gwp_pipeline_pertkm=gwp_pipeline_pertkm,
        gwp_electricity_perkwh=gwp_electricity_perkwh,
        gwp_heat_permJ=gwp_heat_permJ,
        ton_steam_per_kwh=ton_steam_per_kwh,
    )

# Model construction
def build_model(

    data: Mapping[str, Any],
    process_params: Mapping[str, Any],
    env: EnvironmentalFactors,
) -> ModelBundle:

    coops = data["cooperatives"]
    clients_data = data["clients"]
    plants = list(coops.keys())
    clients = list(clients_data.keys())
    cap = {h: float(coops[h]["Production"]) * 1000.0 for h in plants}
    oil = {p: float(coops[p]["Oil"]) for p in plants}  # t oil/year
    demand = {k: float(clients_data[k]["Demand"]) for k in clients}

    eta_e = as_float(process_params, "eta_e")
    eta_h = as_float(process_params, "eta_h")
    be_a = as_float(process_params, "boiler_E_a")
    be_b = as_float(process_params, "boiler_E_b")
    bh_a = as_float(process_params, "boiler_H_a")
    bh_b = as_float(process_params, "boiler_H_b")
    oil_elec_factor = as_float(process_params, "oil_elec_factor")
    oil_heat_factor = as_float(process_params, "oil_heat_factor")
    a_capex = as_float(process_params, "capex_a")
    b_capex = as_float(process_params, "capex_b")
    a_opex = as_float(process_params, "opex_a")
    b_opex = as_float(process_params, "opex_b")

    pi_e = float(data["stream_prices"]["Electricity"])
    pi_h = float(data["stream_prices"]["Steam"])

    dist_hp: Dict[Tuple[str, str], float] = {}
    dist_pk: Dict[Tuple[str, str], float] = {}
    transport_cost_bio: Dict[Tuple[str, str], float] = {}
    steam_cost_fixed: Dict[Tuple[str, str], float] = {}
    steam_cost_var: Dict[Tuple[str, str], float] = {}

    for h in plants:

        origin = (coops[h]["Latitude"], coops[h]["Longitude"])

        for p in plants:

            destination = (coops[p]["Latitude"], coops[p]["Longitude"])
            dist_hp[(h, p)] = BaseDistance(

                origin,
                destination,
                distance_method="geodesic",

            ).get_distance()

            tc = biob.TruckTransportationCost(
                origin_coords=origin,
                destiny_coords=destination,
                distance_method="geodesic",
                cost_per_ton_km=BIOMASS_TRANSPORT_COST_EUR_PER_T_KM,
            )

            transport_cost_bio[(h, p)] = tc.cost_per_ton()

    for p in plants:

        origin = (coops[p]["Latitude"], coops[p]["Longitude"])

        for k in clients:

            destination = (
                clients_data[k]["Latitude"],
                clients_data[k]["Longitude"],
            )

            dist_pk[(p, k)] = BaseDistance(
                origin,
                destination,
                distance_method="geodesic",
            ).get_distance()

            tc = biob.PipelineTransportationCost(
                origin_coords=origin,
                destiny_coords=destination,
                distance_method="geodesic",
                capex_per_km=PIPELINE_CAPEX_EUR_PER_KM,
                loss_cost_per_kwh_km=PIPELINE_LOSS_COST_EUR_PER_KWH_KM,
            )

            steam_cost_fixed[(p, k)] = tc.capex_per_connection()
            steam_cost_var[(p, k)] = tc.opex_per_kWh_km()

    model = pulp.LpProblem("chp_centralized_full_epsilon_constraint", pulp.LpMinimize)

    y = pulp.LpVariable.dicts("y", plants, 0, 1, cat="Binary")
    x = pulp.LpVariable.dicts(
        "x",
        [(h, p) for h in plants for p in plants],
        lowBound=0,
    )

    steam = pulp.LpVariable.dicts(
        "steam",
        [(p, k) for p in plants for k in clients],
        lowBound=0,
    )

    y_steam = pulp.LpVariable.dicts(
        "steam_link",
        [(p, k) for p in plants for k in clients],
        0,
        1,
        cat="Binary",
    )

    steam_waste = pulp.LpVariable.dicts("steam_waste", plants, lowBound=0)
    elec_sell = pulp.LpVariable.dicts("elec_sell", plants, lowBound=0)
    elec_buy = pulp.LpVariable.dicts("elec_buy", plants, lowBound=0)
    heat_buy = pulp.LpVariable.dicts("heat_buy", plants, lowBound=0)
    q = {p: pulp.lpSum(x[(h, p)] for h in plants) for p in plants}
    e_prod = {p: eta_e * q[p] for p in plants}
    h_prod = {p: eta_h * q[p] for p in plants}
    d_elec_boiler = {p: be_a * y[p] + be_b * q[p] for p in plants}
    d_heat_boiler = {p: bh_a * y[p] + bh_b * q[p] for p in plants}

    # Oil-mill utility demand exists only at the selected CHP location
    d_elec_oil = {p: oil_elec_factor * oil[p] * y[p] for p in plants}
    d_heat_oil = {p: oil_heat_factor * oil[p] * y[p] for p in plants}
    d_elec = {p: d_elec_boiler[p] + d_elec_oil[p] for p in plants}
    d_heat = {p: d_heat_boiler[p] + d_heat_oil[p] for p in plants}

    # Piecewise-linear CAPEX with correct adjacency formulation
    q_max = sum(cap.values())
    qb = np.linspace(0.0, q_max, N_CAPEX_SEGMENTS + 1)
    cb = a_capex * np.power(qb, b_capex)
    lam = pulp.LpVariable.dicts(
        "lambda",
        (plants, range(N_CAPEX_SEGMENTS + 1)),
        lowBound=0,
    )

    seg = pulp.LpVariable.dicts(
        "segment",
        (plants, range(N_CAPEX_SEGMENTS)),
        0,
        1,
        cat="Binary",
    )

    capex_lin = {
        p: pulp.lpSum(cb[i] * lam[p][i] for i in range(N_CAPEX_SEGMENTS + 1))
        for p in plants
    }

    q_interp = {
        p: pulp.lpSum(qb[i] * lam[p][i] for i in range(N_CAPEX_SEGMENTS + 1))
        for p in plants
    }

    opex_lin = {p: a_opex * y[p] + b_opex * q[p] for p in plants}

    economic_objective = (
        pulp.lpSum(capex_lin[p] for p in plants)
        + pulp.lpSum(opex_lin[p] for p in plants)
        + pulp.lpSum(
            (transport_cost_bio[(h, p)] / 1000.0) * x[(h, p)]
            for h in plants
            for p in plants
        )
        + pulp.lpSum(
            steam_cost_fixed[(p, k)] * y_steam[(p, k)]
            for p in plants
            for k in clients
        )
        + pulp.lpSum(
            steam_cost_var[(p, k)] * steam[(p, k)]
            for p in plants
            for k in clients
        )
        + pulp.lpSum(pi_e * elec_buy[p] for p in plants)
        - pulp.lpSum(pi_e * elec_sell[p] for p in plants)
        + pulp.lpSum(pi_h * heat_buy[p] for p in plants)
        - pulp.lpSum(
            pi_h * steam[(p, k)] for p in plants for k in clients
        )
    )

    gwp_objective = (
        pulp.lpSum(env.gwp_chp_perkg * q[p] for p in plants)
        + pulp.lpSum(
            env.gwp_truck_pertkm
            * dist_hp[(h, p)]
            * (x[(h, p)] / 1000.0)
            for h in plants
            for p in plants
        )
        + pulp.lpSum(
            env.gwp_pipeline_pertkm
            * env.ton_steam_per_kwh
            * dist_pk[(p, k)]
            * steam[(p, k)]
            for p in plants
            for k in clients
        )
        + pulp.lpSum(
            env.gwp_electricity_perkwh * elec_buy[p] for p in plants
        )
        - pulp.lpSum(
            env.gwp_electricity_perkwh * elec_sell[p] for p in plants
        )
        + pulp.lpSum(
            env.gwp_heat_permJ * 3.6 * heat_buy[p] for p in plants
        )
        - pulp.lpSum(
            env.gwp_heat_permJ * 3.6 * steam[(p, k)]
            for p in plants
            for k in clients
        )
    )

    # Constraint 1: One centralized plant
    model += pulp.lpSum(y[p] for p in plants) == 1, "one_plant"

    # Constraint 2: All biomass must be treated
    for h in plants:
        model += (
            pulp.lpSum(x[(h, p)] for p in plants) == cap[h],
            f"all_biomass_{h}",
        )

    # Constraint 3: Biomass can be sent only to an open plant
    for h in plants:
        for p in plants:
            model += x[(h, p)] <= cap[h] * y[p], f"activate_x_{h}_{p}"

    # Constraint 4: Correct piecewise-linear interpolation and adjacency
    for p in plants:
        model += (
            pulp.lpSum(lam[p][i] for i in range(N_CAPEX_SEGMENTS + 1)) == y[p],
            f"lambda_sum_{p}",
        )

        model += q[p] == q_interp[p], f"q_interpolation_{p}"

        model += (
            pulp.lpSum(seg[p][i] for i in range(N_CAPEX_SEGMENTS)) == y[p],
            f"one_segment_{p}",
        )

        model += lam[p][0] <= seg[p][0], f"adjacency_{p}_0"

        model += (
            lam[p][N_CAPEX_SEGMENTS] <= seg[p][N_CAPEX_SEGMENTS - 1],
            f"adjacency_{p}_{N_CAPEX_SEGMENTS}",
        )

        for i in range(1, N_CAPEX_SEGMENTS):

            model += (
                lam[p][i] <= seg[p][i - 1] + seg[p][i],
                f"adjacency_{p}_{i}",
            )

    # Constraint 5: Electricity balance
    for p in plants:
        model += (
            e_prod[p] + elec_buy[p] == d_elec[p] + elec_sell[p],
            f"electricity_balance_{p}",
        )

    # Constraint 6: Heat balance
    for p in plants:

        model += (
            h_prod[p] + heat_buy[p]
            == d_heat[p]
            + pulp.lpSum(steam[(p, k)] for k in clients)
            + steam_waste[p],
            f"heat_balance_{p}",
        )

    # Constraint 7: Link activation. A client-specific M is tighter than max demand
    for p in plants:

        for k in clients:

            model += (
                steam[(p, k)] <= demand[k] * y_steam[(p, k)],
                f"activate_steam_{p}_{k}",
            )

            model += y_steam[(p, k)] <= y[p], f"link_if_plant_{p}_{k}"

            if dist_pk[(p, k)] > DIST_MAX_KM:
                model += steam[(p, k)] == 0, f"distance_steam_{p}_{k}"
                model += y_steam[(p, k)] == 0, f"distance_link_{p}_{k}"

    # Constraint 8: Each client's demand can be met at most once / partially
    for k in clients:

        model += (
            pulp.lpSum(steam[(p, k)] for p in plants) <= demand[k],
            f"client_demand_{k}",
        )

    # Constraint 9: Temporary objective; it will be replaced before each solve
    set_objective(model, economic_objective)

    return ModelBundle(
        model=model,
        plants=plants,
        clients=clients,
        cap=cap,
        oil=oil,
        demand=demand,
        dist_hp=dist_hp,
        dist_pk=dist_pk,
        transport_cost_bio=transport_cost_bio,
        steam_cost_fixed=steam_cost_fixed,
        steam_cost_var=steam_cost_var,
        y=y,
        x=x,
        steam=steam,
        y_steam=y_steam,
        steam_waste=steam_waste,
        elec_sell=elec_sell,
        elec_buy=elec_buy,
        heat_buy=heat_buy,
        q=q,
        e_prod=e_prod,
        h_prod=h_prod,
        d_elec=d_elec,
        d_heat=d_heat,
        capex_lin=capex_lin,
        opex_lin=opex_lin,
        economic_objective=economic_objective,
        gwp_objective=gwp_objective,
    )

# Solution extraction 
def selected_plant(bundle: ModelBundle) -> str:

    selected = [p for p in bundle.plants if clean(pulp.value(bundle.y[p])) > 0.5]

    if len(selected) != 1:
        raise RuntimeError(f"Expected one selected plant, found: {selected}")

    return selected[0]

def extract_solution(
    bundle: ModelBundle,
    point_id: str,
    epsilon: Optional[float],

) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:

    p_sel = selected_plant(bundle)
    econ = clean(pulp.value(bundle.economic_objective))
    gwp = clean(pulp.value(bundle.gwp_objective))

    biomass_rows: List[Dict[str, Any]] = []

    for h in bundle.plants:
        value = clean(pulp.value(bundle.x[(h, p_sel)]))

        if value <= 0:
            continue

        biomass_rows.append(
            {
                "Point": point_id,
                "Origin": h,
                "Destination plant": p_sel,
                "Biomass flow (kg/year)": value,
                "Distance (km)": bundle.dist_hp[(h, p_sel)],
                "Transport cost (EUR/year)": (
                    bundle.transport_cost_bio[(h, p_sel)] * value / 1000.0
                ),
            }
        )

    steam_rows: List[Dict[str, Any]] = []

    for k in bundle.clients:

        value = clean(pulp.value(bundle.steam[(p_sel, k)]))

        if value <= 0:
            continue

        steam_rows.append(
            {
                "Point": point_id,
                "Plant": p_sel,
                "Client": k,
                "Steam sold (kWh/year)": value,
                "Client demand (kWh/year)": bundle.demand[k],
                "Distance (km)": bundle.dist_pk[(p_sel, k)],
                "Pipeline binary": clean(pulp.value(bundle.y_steam[(p_sel, k)])),
            }
        )

    total_steam = sum(row["Steam sold (kWh/year)"] for row in steam_rows)

    q_value = clean(pulp.value(bundle.q[p_sel]))

    summary = {
        "Point": point_id,
        "Epsilon GWP (kg CO2-eq/year)": epsilon,
        "Annual cost (EUR/year)": econ,
        "GWP (kg CO2-eq/year)": gwp,
        "Selected plant": p_sel,
        "Biomass treated (kg/year)": q_value,
        "Electricity produced (kWh/year)": clean(
            pulp.value(bundle.e_prod[p_sel])
        ),
        "Electricity bought (kWh/year)": clean(
            pulp.value(bundle.elec_buy[p_sel])
        ),
        "Electricity sold (kWh/year)": clean(
            pulp.value(bundle.elec_sell[p_sel])
        ),
        "Heat produced (kWh/year)": clean(pulp.value(bundle.h_prod[p_sel])),
        "Heat bought (kWh/year)": clean(pulp.value(bundle.heat_buy[p_sel])),
        "Steam sold (kWh/year)": total_steam,
        "Steam wasted (kWh/year)": clean(
            pulp.value(bundle.steam_waste[p_sel])
        ),
        "CAPEX annualized (EUR/year)": clean(
            sum(pulp.value(bundle.capex_lin[p]) or 0.0 for p in bundle.plants)
        ),
        "OPEX (EUR/year)": clean(
            sum(pulp.value(bundle.opex_lin[p]) or 0.0 for p in bundle.plants)
        ),
    }

    return summary, pd.DataFrame(biomass_rows), pd.DataFrame(steam_rows)

def remove_duplicate_and_dominated_points(df: pd.DataFrame) -> pd.DataFrame:
    """Keep unique, non-dominated points for two minimization objectives"""

    if df.empty:
        return df.copy()

    ordered = df.sort_values(
        ["GWP (kg CO2-eq/year)", "Annual cost (EUR/year)"]
    ).reset_index(drop=True)

    keep: List[int] = []
    best_cost = float("inf")

    for idx, row in ordered.iterrows():

        cost = float(row["Annual cost (EUR/year)"])

        if cost < best_cost - DOMINANCE_ABS_TOL:
            keep.append(idx)
            best_cost = cost

    filtered = ordered.loc[keep].copy()

    filtered = filtered.drop_duplicates(
        subset=["Annual cost (EUR/year)", "GWP (kg CO2-eq/year)"],
        keep="first",
    )

    return filtered.reset_index(drop=True)

# Epsilon-constraint algorithm

def solve_anchor(
    bundle: ModelBundle,
    solver: pulp.LpSolver,
    primary: str,
    point_id: str,
) -> Dict[str, Any]:

    """Lexicographic anchor: optimize primary, then the other objective"""

    if primary == "cost":
        first = bundle.economic_objective
        second = bundle.gwp_objective
        constraint_name = f"fix_cost_{point_id}"

    elif primary == "gwp":
        first = bundle.gwp_objective
        second = bundle.economic_objective
        constraint_name = f"fix_gwp_{point_id}"

    else:
        raise ValueError("primary must be 'cost' or 'gwp'")

    set_objective(bundle.model, first)
    solve_checked(bundle.model, solver, f"Anchor {primary}: first stage")
    first_opt = clean(pulp.value(first))
    tol = max(COST_FIX_ABS_TOL, COST_FIX_REL_TOL * abs(first_opt))
    bundle.model += first <= first_opt + tol, constraint_name
    set_objective(bundle.model, second)
    solve_checked(bundle.model, solver, f"Anchor {primary}: second stage")
    summary, _, _ = extract_solution(bundle, point_id, epsilon=None)
    del bundle.model.constraints[constraint_name]
    return summary

def solve_epsilon_point(
    bundle: ModelBundle,
    solver: pulp.LpSolver,
    epsilon: float,
    point_number: int,
) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:

    """
    Stage 1: minimize cost subject to GWP <= epsilon

    Stage 2: minimize GWP while fixing cost at its stage-1 optimum
    """

    eps_name = f"epsilon_gwp_{point_number}"
    cost_fix_name = f"fix_cost_epsilon_{point_number}"
    bundle.model += bundle.gwp_objective <= float(epsilon), eps_name
    set_objective(bundle.model, bundle.economic_objective)
    solve_checked(bundle.model, solver, f"Epsilon point {point_number}: cost stage")
    best_cost = clean(pulp.value(bundle.economic_objective))
    cost_tol = max(COST_FIX_ABS_TOL, COST_FIX_REL_TOL * abs(best_cost))

    bundle.model += (
        bundle.economic_objective <= best_cost + cost_tol,
        cost_fix_name,
    )

    set_objective(bundle.model, bundle.gwp_objective)
    solve_checked(bundle.model, solver, f"Epsilon point {point_number}: GWP stage")

    result = extract_solution(
        bundle,
        point_id=f"P{point_number:02d}",
        epsilon=float(epsilon),
    )

    del bundle.model.constraints[cost_fix_name]
    del bundle.model.constraints[eps_name]

    return result

def run_epsilon_constraint(
    bundle: ModelBundle,
    n_points: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    if n_points < 2:
        raise ValueError("N_PARETO_POINTS must be at least 2")

    solver = make_solver()

    # Payoff-table anchors
    anchor_cost = solve_anchor(bundle, solver, "cost", "Anchor_cost")
    anchor_gwp = solve_anchor(bundle, solver, "gwp", "Anchor_GWP")
    anchors_df = pd.DataFrame([anchor_cost, anchor_gwp])
    gwp_min = float(anchor_gwp["GWP (kg CO2-eq/year)"])
    gwp_at_cost_min = float(anchor_cost["GWP (kg CO2-eq/year)"])

    if gwp_at_cost_min < gwp_min - DOMINANCE_ABS_TOL:

        raise RuntimeError(
            "Payoff-table inconsistency: GWP at the cost optimum is below the "
            "computed minimum GWP. Check solver tolerances and model equations."
        )

    # A uniform epsilon grid in objective space. Since GWP can be negative, linspace is preferable to percentage multipliers.
    epsilons = np.linspace(gwp_min, gwp_at_cost_min, n_points)

    summaries: List[Dict[str, Any]] = []
    biomass_frames: List[pd.DataFrame] = []
    steam_frames: List[pd.DataFrame] = []

    for idx, epsilon in enumerate(epsilons, start=1):
        print(
            f"Solving epsilon point {idx}/{n_points}: "
            f"GWP <= {epsilon:,.6f} kg CO2-eq/year"
        )

        summary, biomass_df, steam_df = solve_epsilon_point(
            bundle,
            solver,
            epsilon=float(epsilon),
            point_number=idx,
        )

        summaries.append(summary)

        if not biomass_df.empty:
            biomass_frames.append(biomass_df)

        if not steam_df.empty:
            steam_frames.append(steam_df)

    all_points_df = pd.DataFrame(summaries)

    pareto_df = remove_duplicate_and_dominated_points(all_points_df)

    biomass_all = (
        pd.concat(biomass_frames, ignore_index=True)
        if biomass_frames
        else pd.DataFrame()
    )

    steam_all = (
        pd.concat(steam_frames, ignore_index=True)
        if steam_frames
        else pd.DataFrame()
    )

    return anchors_df, all_points_df, pareto_df, biomass_all, steam_all

# Fixed-location local pareto fronts
def classify_candidate_solutions(df: pd.DataFrame) -> pd.DataFrame:
    """Classify candidate operating points as globally dominated/non-dominated
    Cost and GWP are both minimized. Duplicate objective points are retained,
    but are not allowed to dominate each other solely because they are equal
    """

    if df.empty:
        return df.copy()

    cost_col = "Annual cost (EUR/year)"
    gwp_col = "GWP (kg CO2-eq/year)"
    result = df.copy().reset_index(drop=True)
    dominated_flags: List[bool] = []
    dominators: List[str] = []

    for i, row_i in result.iterrows():

        is_dominated = False
        dominated_by = ""

        ci = float(row_i[cost_col])
        gi = float(row_i[gwp_col])

        for j, row_j in result.iterrows():

            if i == j:
                continue

            cj = float(row_j[cost_col])
            gj = float(row_j[gwp_col])

            no_worse = (
                cj <= ci + DOMINANCE_ABS_TOL
                and gj <= gi + DOMINANCE_ABS_TOL
            )

            strictly_better = (
                cj < ci - DOMINANCE_ABS_TOL
                or gj < gi - DOMINANCE_ABS_TOL
            )

            if no_worse and strictly_better:

                is_dominated = True
                dominated_by = (
                    f"{row_j['Selected plant']} ({row_j['Point']})"
                )

                break

        dominated_flags.append(is_dominated)
        dominators.append(dominated_by)

    result["Dominated"] = dominated_flags
    result["Dominated by"] = dominators

    return result

def solve_fixed_location_fronts(
    bundle: ModelBundle,
    n_points_per_location: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    """Calculate a local epsilon-constraint front for every plant location
    For each candidate location:

    1. Fix y[plant] = 1

    2. Calculate the local cost and GWP anchors

    3. Sweep epsilon between the local environmental optimum and the GWP
    attained at the local economic optimum

    4. Retain unique local operating configurations

    All local points are then classified globally as dominated or
    non-dominated. This is the correct comparison because one location can
    have several operating configurations (for example, with or without a
    steam pipeline)
    """

    if n_points_per_location < 2:
        raise ValueError("N_LOCATION_PARETO_POINTS must be at least 2")

    solver = make_solver()

    summary_rows: List[Dict[str, Any]] = []
    anchor_rows: List[Dict[str, Any]] = []
    biomass_frames: List[pd.DataFrame] = []
    steam_frames: List[pd.DataFrame] = []

    global_counter = 0

    for location_index, plant in enumerate(bundle.plants, start=1):
        print(
            f"Solving local Pareto front {location_index}/{len(bundle.plants)}: "
            f"{plant}"
        )

        safe_id = "".join(ch if ch.isalnum() else "_" for ch in plant)
        location_constraint = f"local_front_location_{safe_id}"
        bundle.model += bundle.y[plant] == 1, location_constraint

        # Local anchors while the location is fixed
        anchor_cost = solve_anchor(
            bundle,
            solver,
            primary="cost",
            point_id=f"L{location_index:02d}_Anchor_cost",
        )

        anchor_gwp = solve_anchor(
            bundle,
            solver,
            primary="gwp",
            point_id=f"L{location_index:02d}_Anchor_GWP",
        )

        for anchor, anchor_type in (
            (anchor_cost, "Local cost anchor"),
            (anchor_gwp, "Local GWP anchor"),
        ):

            anchor = dict(anchor)
            anchor["Fixed location"] = plant
            anchor["Anchor type"] = anchor_type
            anchor_rows.append(anchor)

        gwp_min = float(anchor_gwp["GWP (kg CO2-eq/year)"])
        gwp_at_cost_min = float(anchor_cost["GWP (kg CO2-eq/year)"])

        if gwp_at_cost_min < gwp_min - DOMINANCE_ABS_TOL:

            del bundle.model.constraints[location_constraint]

            raise RuntimeError(
                f"Local payoff inconsistency for {plant}: GWP at the cost "
                "optimum is better than the local minimum GWP."
            )

        # If both anchors coincide, one epsilon is enough. Otherwise use the
        # requested grid. Negative GWP values are handled correctly by linspace
        if abs(gwp_at_cost_min - gwp_min) <= DOMINANCE_ABS_TOL:
            epsilons = np.array([gwp_min])

        else:
            epsilons = np.linspace(
                gwp_min,
                gwp_at_cost_min,
                n_points_per_location,
            )

        local_rows: List[Dict[str, Any]] = []
        local_biomass: List[pd.DataFrame] = []
        local_steam: List[pd.DataFrame] = []

        for local_index, epsilon in enumerate(epsilons, start=1):

            global_counter += 1

            summary, biomass_df, steam_df = solve_epsilon_point(
                bundle,
                solver,
                epsilon=float(epsilon),
                point_number=global_counter,
             )

            point_id = f"L{location_index:02d}_P{local_index:02d}"

            summary["Point"] = point_id
            summary["Fixed location"] = plant
            summary["Local epsilon index"] = local_index
            local_rows.append(summary)

            if not biomass_df.empty:
                biomass_df = biomass_df.copy()
                biomass_df["Point"] = point_id
                biomass_df["Fixed location"] = plant
                local_biomass.append(biomass_df)

            if not steam_df.empty:
                steam_df = steam_df.copy()
                steam_df["Point"] = point_id
                steam_df["Fixed location"] = plant
                local_steam.append(steam_df)

        # Remove repeated operating points generated by several epsilon values
        # for the same discrete configuration

        local_df = pd.DataFrame(local_rows)
        local_df = local_df.sort_values(
            ["GWP (kg CO2-eq/year)", "Annual cost (EUR/year)"]
        ).drop_duplicates(

            subset=[
                "Selected plant",
                "Annual cost (EUR/year)",
                "GWP (kg CO2-eq/year)",
                "Steam sold (kWh/year)",
            ],
            keep="first",
        )

        summary_rows.extend(local_df.to_dict("records"))
        kept_ids = set(local_df["Point"])

        for frame in local_biomass:

            if str(frame.iloc[0]["Point"]) in kept_ids:
                biomass_frames.append(frame)

        for frame in local_steam:

            if str(frame.iloc[0]["Point"]) in kept_ids:
                steam_frames.append(frame)

        del bundle.model.constraints[location_constraint]

    all_local_df = pd.DataFrame(summary_rows)
    classified_df = classify_candidate_solutions(all_local_df)
    classified_df = classified_df.sort_values(
        ["Dominated", "GWP (kg CO2-eq/year)", "Annual cost (EUR/year)"]
    ).reset_index(drop=True)

    local_anchors_df = pd.DataFrame(anchor_rows)
    biomass_all = (
        pd.concat(biomass_frames, ignore_index=True)
        if biomass_frames else pd.DataFrame()
    )

    steam_all = (
        pd.concat(steam_frames, ignore_index=True)
        if steam_frames else pd.DataFrame()
    )

    return classified_df, local_anchors_df, biomass_all, steam_all

# Outputs
def save_outputs(
    anchors_df: pd.DataFrame,
    all_points_df: pd.DataFrame,
    pareto_df: pd.DataFrame,
    biomass_df: pd.DataFrame,
    steam_df: pd.DataFrame,
    local_points_df: pd.DataFrame,
    local_anchors_df: pd.DataFrame,
    local_biomass_df: pd.DataFrame,
    local_steam_df: pd.DataFrame,
    env: EnvironmentalFactors,
) -> None:

    RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)

    output_file = RESULTS_FOLDER / "chp_centralized_full_epsilon_pareto_results.xlsx"

    env_df = pd.DataFrame(
        {
            "Parameter": list(env.__dict__.keys()),
            "Value": list(env.__dict__.values()),
        }
    )

    with pd.ExcelWriter(output_file) as writer:
        anchors_df.to_excel(writer, sheet_name="Payoff_table", index=False)
        all_points_df.to_excel(writer, sheet_name="All_epsilon_points", index=False)
        pareto_df.to_excel(writer, sheet_name="Pareto_front", index=False)
        biomass_df.to_excel(writer, sheet_name="Biomass_flows", index=False)
        steam_df.to_excel(writer, sheet_name="Steam_flows", index=False)
        local_points_df.to_excel(writer, sheet_name="Local_Pareto_points", index=False)
        local_anchors_df.to_excel(writer, sheet_name="Local_payoff_tables", index=False)
        local_biomass_df.to_excel(
            writer, sheet_name="Local_biomass", index=False
        )
        local_steam_df.to_excel(
            writer, sheet_name="Local_steam", index=False
        )
        env_df.to_excel(writer, sheet_name="GWP_factors", index=False)

    csv_file = RESULTS_FOLDER / "chp_centralized_full_pareto_front.csv"

    pareto_df.to_csv(csv_file, index=False)

    # Pareto plot. Do not use scientific offset that hides the real values
    plt.figure(figsize=(8, 6))

    plt.plot(
        pareto_df["GWP (kg CO2-eq/year)"],
        pareto_df["Annual cost (EUR/year)"],
        marker="o",
    )

    for _, row in pareto_df.iterrows():

        plt.annotate(
            str(row["Selected plant"]),
            (
                row["GWP (kg CO2-eq/year)"],
                row["Annual cost (EUR/year)"],
            ),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
        )

    plt.xlabel("Global warming potential (kg CO$_2$-eq/year)")
    plt.ylabel("Net annual cost (EUR/year)")
    plt.title("CHP centralized full-treatment Pareto front: economic cost vs GWP")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(
        RESULTS_FOLDER / "chp_centralized_full_epsilon_pareto_front.png",
        dpi=300,
    )
    plt.close()

    # All locally efficient operating points, classified globally
    dominated_df = local_points_df[local_points_df["Dominated"]].copy()
    nondominated_df = local_points_df[~local_points_df["Dominated"]].copy()
    nondominated_df = nondominated_df.sort_values(
        "GWP (kg CO2-eq/year)"
    )

    plt.figure(figsize=(10, 7))

    if not dominated_df.empty:
        plt.scatter(
            dominated_df["GWP (kg CO2-eq/year)"],
            dominated_df["Annual cost (EUR/year)"],
            alpha=0.55,
            label="Dominated configurations",
        )

    if not nondominated_df.empty:
        plt.scatter(
            nondominated_df["GWP (kg CO2-eq/year)"],
            nondominated_df["Annual cost (EUR/year)"],
            s=90,
            label="Non-dominated configurations",
        )

        plt.plot(
            nondominated_df["GWP (kg CO2-eq/year)"],
            nondominated_df["Annual cost (EUR/year)"],
            linewidth=2,
            label="Pareto front",
        )

    # Label only globally non-dominated points; labelling every dominated point
    # makes the figure unreadable
    for _, row in nondominated_df.iterrows():

        plt.annotate(

            str(row["Selected plant"]),
            (
                row["GWP (kg CO2-eq/year)"],
                row["Annual cost (EUR/year)"],
            ),

            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7,
        )

    plt.xlabel("Net GWP (kg CO$_2$-eq/year)")
    plt.ylabel("Net annual cost (EUR/year)")
    plt.title("Candidate operating configurations and global Pareto front")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    location_plot = (
        RESULTS_FOLDER / "chp_centralized_full_pareto.png"
    )

    plt.savefig(location_plot, dpi=300)
    plt.close()

    print(f"\nResults saved to: {output_file}")
    print(f"Pareto plot saved to: {RESULTS_FOLDER / 'chp_centralized_full_pareto_front.png'}")
    print(f"Location plot saved to: {location_plot}")

# Main
def main() -> None:

    print(f"Global epsilon points requested: {N_PARETO_POINTS}")
    print(f"Local epsilon points per location: {N_LOCATION_PARETO_POINTS}")

    data = load_json(DATA_FILE)
    economic_process_params = load_process_params(ECON_PARAM_MODULES, ECON_PARAM_FILE, "NAC")
    gwp_process_params = load_process_params(GWP_PARAM_MODULES, GWP_PROCESS_PARAM_FILE, "CF")
    environmental_factors = calculate_environmental_factors(
        data,
        gwp_process_params,
    )
    print("\nEnvironmental factors used:")

    for key, value in environmental_factors.__dict__.items():
        print(f"  {key}: {value:.12g}")

    bundle = build_model(
        data=data,
        process_params=economic_process_params,
        env=environmental_factors,
    )
    (
        anchors_df,
        all_points_df,
        pareto_df,
        biomass_df,
        steam_df,
    ) = run_epsilon_constraint(bundle, N_PARETO_POINTS)
    (
        local_points_df,
        local_anchors_df,
        local_biomass_df,
        local_steam_df,
    ) = solve_fixed_location_fronts(
        bundle,
        N_LOCATION_PARETO_POINTS,
    )

    print("\nPayoff table:")
    print(
        anchors_df[
            [
                "Point",
                "Annual cost (EUR/year)",
                "GWP (kg CO2-eq/year)",
                "Selected plant",
            ]
        ].to_string(index=False)
    )

    print("\nNon-dominated Pareto points:")
    print(
        pareto_df[
            [
                "Point",
                "Annual cost (EUR/year)",
                "GWP (kg CO2-eq/year)",
                "Selected plant",
                "Steam sold (kWh/year)",
            ]
        ].to_string(index=False)
    )

    print("\nGlobally non-dominated configurations from all local fronts:")

    non_dom_local = local_points_df[~local_points_df["Dominated"]]

    print(
        non_dom_local[
            [
                "Point",
                "Selected plant",
                "Annual cost (EUR/year)",
                "GWP (kg CO2-eq/year)",
                "Steam sold (kWh/year)",
            ]
        ].to_string(index=False)
    )

    save_outputs(
        anchors_df,
        all_points_df,
        pareto_df,
        biomass_df,
        steam_df,
        local_points_df,
        local_anchors_df,
        local_biomass_df,
        local_steam_df,
        environmental_factors,
    )

if __name__ == "__main__":
    main()