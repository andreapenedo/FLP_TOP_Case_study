
"""
Biomass transport cost sensitivity analysis for OPO optimization.

This module evaluates how the unit cost of biomass transportation affects
the optimal location and net annual cost (NAC) of a decentralized olive
pomace oil extraction and combined heat and power (OPO) facility.

For each biomass transport cost scenario, a mixed-integer linear
programming (MILP) model minimizes the net annual cost.

The model accounts for:
    - Annualized capital expenditure (CAPEX).
    - Operating expenditure (OPEX).
    - Biomass transportation between cooperatives and candidate sites.
    - Steam distribution infrastructure and operating costs.
    - Electricity and heat purchases.
    - Revenues from electricity, steam, and extracted oil sales.

The nonlinear CAPEX scaling relationship is approximated using a
piecewise-linear formulation with adjacent interpolation segments.

Sensitivity parameter
---------------------
Biomass transportation cost: EUR/(t km).

All other techno-economic parameters remain constant.

Input data
----------
data/opo_data.json

Economic surrogate coefficients:
process_scale.NAC OPO model, or a previously exported JSON file.

Outputs
-------
results/sensitivity/opo/decentralized/partial/

    opo_decentralized_partial_sensitivity.xlsx
    opo_decentralized_partial_sensitivity.csv
    opo_decentralized_partial_sensitivity.png

The exported results include the selected facility location, NAC,
biomass processed, oil production, transport costs, and selected
operational indicators for each sensitivity scenario.
"""

from __future__ import annotations

import importlib
import json
import sys

from pathlib import Path
from typing import Any, Dict, Mapping, Tuple

import numpy as np
import scipy.stats
import scipy.stats.kde

import numba

if not hasattr(numba.types, "bool"):
    numba.types.bool = numba.types.bool_

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pulp

# Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[3]

CODE_ROOT = PROJECT_ROOT / "code"

if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from territorial_scale.transport import BaseDistance

# Input data
DATA_FILE = PROJECT_ROOT / "data" / "opo_data.json"

# Output directory
RESULTS_FOLDER = (
    PROJECT_ROOT
    / "results"
    / "sensitivity"
    / "opo"
    / "decentralized"
    / "partial"
)

# Economic process parameters
ECON_PARAM_MODULES = (
    "process_scale.NAC.opo_nac_system",
    "process_scale.NAC.opo_economic_system",
)

ECON_PARAM_FILE = (
    PROJECT_ROOT
    / "results"
    / "opo"
    / "NAC"
    / "param_adjust"
    / "opo_economic_params.json"
)

# Sensitivity configuration
TRANSPORT_COST_RANGE = np.round(
    np.arange(0.01, 5.0, 0.1),
    3,
)

# Maximum distance between the OPO facility and steam customers
DIST_MAX_KM = 2.0

# Steam distribution costs
PIPELINE_CAPEX_EUR_PER_KM = 50_000.0
PIPELINE_LOSS_COST_EUR_PER_KWH_KM = 0.02

# Number of segments for the CAPEX approximation
N_CAPEX_SEGMENTS = 30

# Solver configuration.
SOLVER_MSG = False

# Data loading
def load_json(path: Path) -> Dict[str, Any]:
    """
    Load a JSON file.

    Parameters
    ----------
    path : Path
        Absolute path to the JSON file.

    Returns
    -------
    dict
        Parsed JSON content.

    Raises
    ------
    FileNotFoundError
        If the requested file does not exist.
    """

    if not path.is_file():
        raise FileNotFoundError(
            f"Required input file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_process_params() -> Dict[str, Any]:
    """
    Load calibrated OPO economic surrogate coefficients.

    Previously exported JSON coefficients are preferred because
    importing the process-scale model may execute BioSTEAM
    simulations and generate figures.

    If no JSON export exists, the configured process-scale
    modules are inspected for their fitted parameters.

    Returns
    -------
    dict
        Economic surrogate coefficients.
    """

    if ECON_PARAM_FILE.is_file():
        print(
            f"Economic parameters loaded from: {ECON_PARAM_FILE}"
        )
        return load_json(ECON_PARAM_FILE)

    errors = []

    for module_name in ECON_PARAM_MODULES:

        try:
            plt.figure()
            plt.close("all")

            np.set_printoptions(legacy=False)

            module = importlib.import_module(module_name)

            np.set_printoptions(legacy=False)

        except ModuleNotFoundError as exc:
            errors.append(str(exc))
            continue

        params = getattr(module, "params_export", None)

        if params is not None:

            if not isinstance(params, Mapping):
                raise TypeError(
                    f"{module_name}.params_export must be a mapping."
                )

            print(
                f"Economic parameters loaded from: {module_name}"
            )

            return dict(params)

        original_names = (
            "eta_e",
            "eta_h",
            "eta_oil",
            "pe_a",
            "pe_b",
            "ph_a",
            "ph_b",
            "olive_oil_elec_factor",
            "olive_oil_heat_factor",
            "a_capex",
            "b_capex",
            "a_opex",
            "b_opex",
        )

        if all(hasattr(module, name) for name in original_names):
            print(
                f"Economic parameters loaded from: {module_name}"
            )

            return {
                name: getattr(module, name)
                for name in original_names
            }

        errors.append(
            f"{module_name}: required coefficients not found"
        )

    raise FileNotFoundError(
        "OPO economic surrogate parameters could not be loaded.\n"
        f"Checked JSON: {ECON_PARAM_FILE}\n"
        f"Checked modules: {ECON_PARAM_MODULES}\n"
        f"Details: {errors}"
    )

def get_parameter(
    params: Mapping[str, Any],
    *names: str,
) -> float:
    """
    Retrieve a required numerical surrogate coefficient
    """

    for name in names:
        if name in params:
            value = params[name]

            if isinstance(value, (list, tuple, np.ndarray)):
                if len(value) == 0:
                    raise ValueError(
                        f"Empty coefficient array: {name}"
                    )
                value = value[0]

            return float(value)

    raise KeyError(
        "Missing OPO economic surrogate coefficient. "
        f"Accepted names: {names}"
    )

# Distance calculations
def calculate_distances(
    cooperatives: Mapping[str, Any],
    polygons: Mapping[str, Any],
    clients: Mapping[str, Any],
) -> Tuple[
    Dict[Tuple[str, str], float],
    Dict[Tuple[str, str], float],
]:
    """
    Calculate geographical distances between network nodes.

    Candidate OPO locations include both cooperatives and
    industrial polygons.

    Biomass sources are restricted to cooperatives.

    Two distance matrices are generated:
        1. Cooperative-to-candidate biomass transport distances.
        2. Candidate-to-client steam distribution distances.

    Distances are calculated once and reused across all
    sensitivity scenarios.

    Returns
    -------
    dist_hp : dict
        Biomass transportation distances in km.
    dist_pk : dict
        Steam distribution distances in km.
    """

    biomass_sources = list(cooperatives.keys())
    plants = list(cooperatives.keys()) + list(polygons.keys())

    def coords(location: str) -> Tuple[float, float]:
        if location in cooperatives:
            node = cooperatives[location]
        else:
            node = polygons[location]

        return (
            float(node["Latitude"]),
            float(node["Longitude"]),
        )

    dist_hp = {}
    dist_pk = {}

    # Biomass transport
    for h in biomass_sources:
        for p in plants:
            dist_hp[(h, p)] = BaseDistance(
                coords(h),
                coords(p),
                distance_method="geodesic",
            ).get_distance()

    # Steam distribution
    for p in plants:
        for k in clients:
            destination = (
                float(clients[k]["Latitude"]),
                float(clients[k]["Longitude"]),
            )

            dist_pk[(p, k)] = BaseDistance(
                coords(p),
                destination,
                distance_method="geodesic",
            ).get_distance()

    return dist_hp, dist_pk

# MILP optimization model
def solve_sensitivity_scenario(
    cost_bio: float,
    data: Mapping[str, Any],
    params: Mapping[str, Any],
    dist_hp: Mapping[Tuple[str, str], float],
    dist_pk: Mapping[Tuple[str, str], float],
) -> Dict[str, Any]:
    """
    Solve the decentralized OPO facility-location model.

    Parameters
    ----------
    cost_bio : float
        Biomass transportation cost in EUR/(t km).

    data : mapping
        Territorial network and process data.

    params : mapping
        Economic process surrogate coefficients.

    dist_hp : mapping
        Cooperative-to-candidate distances in km.

    dist_pk : mapping
        Candidate-to-client distances in km.

    Returns
    -------
    dict
        Optimal location, NAC, biomass transport cost,
        oil production, and relevant operating results.
    """

    coops = data["cooperatives"]
    polygons = data["polygons"]
    clients_data = data["clients"]

    biomass_sources = list(coops.keys())
    plants = list(coops.keys()) + list(polygons.keys())
    clients = list(clients_data.keys())

    if len(plants) != len(set(plants)):
        raise ValueError(
            "Cooperative and polygon location names must be unique."
        )

    # Supply and demand parameters
    cap = {
        h: float(coops[h]["Production"]) * 1000.0
        for h in biomass_sources
    }

    oil = {
        p: float(coops[p]["Oil"]) if p in coops else 0.0
        for p in plants
    }

    demand = {
        k: float(clients_data[k]["Demand"])
        for k in clients
    }

    # Economic surrogate coefficients
    eta_e = get_parameter(params, "eta_e")
    eta_h = get_parameter(params, "eta_h")
    eta_oil = get_parameter(params, "eta_oil")

    pe_a = get_parameter(
        params, "pe_a", "process_E_a", "electricity_a"
    )
    pe_b = get_parameter(
        params, "pe_b", "process_E_b", "electricity_b"
    )

    ph_a = get_parameter(
        params, "ph_a", "process_H_a", "heat_a"
    )
    ph_b = get_parameter(
        params, "ph_b", "process_H_b", "heat_b"
    )

    olive_oil_elec_factor = get_parameter(
        params,
        "olive_oil_elec_factor",
        "oil_elec_factor",
    )

    olive_oil_heat_factor = get_parameter(
        params,
        "olive_oil_heat_factor",
        "oil_heat_factor",
    )

    a_capex = get_parameter(
        params, "a_capex", "capex_a"
    )
    b_capex = get_parameter(
        params, "b_capex", "capex_b"
    )

    a_opex = get_parameter(
        params, "a_opex", "opex_a"
    )
    b_opex = get_parameter(
        params, "b_opex", "opex_b"
    )

    # Energy and product prices
    pi_e = float(
        data["stream_prices"]["Electricity"]
    )

    pi_h = float(
        data["stream_prices"]["Steam"]
    )

    pi_oil = float(
        data["stream_prices"]["Oil"]
    )

    # Biomass transport costs
    transport_cost_bio = {
        (h, p): dist_hp[(h, p)] * cost_bio
        for h in biomass_sources
        for p in plants
    }

    # Steam infrastructure and distribution costs
    steam_cost_fixed = {
        (p, k): (
            dist_pk[(p, k)]
            * PIPELINE_CAPEX_EUR_PER_KM
        )
        for p in plants
        for k in clients
    }

    steam_cost_var = {
        (p, k): (
            dist_pk[(p, k)]
            * PIPELINE_LOSS_COST_EUR_PER_KWH_KM
        )
        for p in plants
        for k in clients
    }

    # Optimization problem
    model = pulp.LpProblem(
        "opo_decentralized_partial_sensitivity",
        pulp.LpMinimize,
    )

    y = pulp.LpVariable.dicts(
        "y",
        plants,
        lowBound=0,
        upBound=1,
        cat="Binary",
    )

    x = pulp.LpVariable.dicts(
        "x",
        [
            (h, p)
            for h in biomass_sources
            for p in plants
        ],
        lowBound=0,
    )

    steam = pulp.LpVariable.dicts(
        "steam",
        [
            (p, k)
            for p in plants
            for k in clients
        ],
        lowBound=0,
    )

    y_steam = pulp.LpVariable.dicts(
        "steam_link",
        [
            (p, k)
            for p in plants
            for k in clients
        ],
        lowBound=0,
        upBound=1,
        cat="Binary",
    )

    steam_waste = pulp.LpVariable.dicts(
        "steam_waste",
        plants,
        lowBound=0,
    )

    elec_sell = pulp.LpVariable.dicts(
        "elec_sell",
        plants,
        lowBound=0,
    )

    elec_buy = pulp.LpVariable.dicts(
        "elec_buy",
        plants,
        lowBound=0,
    )

    heat_buy = pulp.LpVariable.dicts(
        "heat_buy",
        plants,
        lowBound=0,
    )

    q = {
        p: pulp.lpSum(
            x[(h, p)] for h in biomass_sources
        )
        for p in plants
    }

    e_prod = {
        p: eta_e * q[p]
        for p in plants
    }

    h_prod = {
        p: eta_h * q[p]
        for p in plants
    }

    oil_prod = {
        p: eta_oil * q[p]
        for p in plants
    }

    d_elec_process = {
        p: pe_a * y[p] + pe_b * q[p]
        for p in plants
    }

    d_heat_process = {
        p: ph_a * y[p] + ph_b * q[p]
        for p in plants
    }

    d_elec_oil = {
        p: olive_oil_elec_factor * oil[p] * y[p]
        for p in plants
    }

    d_heat_oil = {
        p: olive_oil_heat_factor * oil[p] * y[p]
        for p in plants
    }

    d_elec = {
        p: d_elec_process[p] + d_elec_oil[p]
        for p in plants
    }

    d_heat = {
        p: d_heat_process[p] + d_heat_oil[p]
        for p in plants
    }

    # Piecewise-linear CAPEX approximation
    q_max = sum(cap.values())

    qb = np.linspace(
        0.0,
        q_max,
        N_CAPEX_SEGMENTS + 1,
    )

    cb = a_capex * np.power(qb, b_capex)

    lam = pulp.LpVariable.dicts(
        "lambda",
        (plants, range(N_CAPEX_SEGMENTS + 1)),
        lowBound=0,
    )

    seg = pulp.LpVariable.dicts(
        "segment",
        (plants, range(N_CAPEX_SEGMENTS)),
        lowBound=0,
        upBound=1,
        cat="Binary",
    )

    capex_lin = {
        p: pulp.lpSum(
            cb[i] * lam[p][i]
            for i in range(N_CAPEX_SEGMENTS + 1)
        )
        for p in plants
    }

    q_interp = {
        p: pulp.lpSum(
            qb[i] * lam[p][i]
            for i in range(N_CAPEX_SEGMENTS + 1)
        )
        for p in plants
    }

    # OPEX approximation
    opex_lin = {
        p: a_opex * y[p] + b_opex * q[p]
        for p in plants
    }

    # Objective function: net annual cost
    capex_total = pulp.lpSum(
        capex_lin[p] for p in plants
    )

    opex_total = pulp.lpSum(
        opex_lin[p] for p in plants
    )

    biomass_transport_total = pulp.lpSum(
        transport_cost_bio[(h, p)]
        * x[(h, p)] / 1000.0
        for h in biomass_sources
        for p in plants
    )

    steam_transport_fixed_total = pulp.lpSum(
        steam_cost_fixed[(p, k)]
        * y_steam[(p, k)]
        for p in plants
        for k in clients
    )

    steam_transport_variable_total = pulp.lpSum(
        steam_cost_var[(p, k)]
        * steam[(p, k)]
        for p in plants
        for k in clients
    )

    electricity_purchase_total = pulp.lpSum(
        pi_e * elec_buy[p]
        for p in plants
    )

    electricity_revenue_total = pulp.lpSum(
        pi_e * elec_sell[p]
        for p in plants
    )

    heat_purchase_total = pulp.lpSum(
        pi_h * heat_buy[p]
        for p in plants
    )

    steam_revenue_total = pulp.lpSum(
        pi_h * steam[(p, k)]
        for p in plants
        for k in clients
    )

    oil_revenue_total = pulp.lpSum(
        pi_oil * oil_prod[p]
        for p in plants
    )

    model += (
        capex_total
        + opex_total
        + biomass_transport_total
        + steam_transport_fixed_total
        + steam_transport_variable_total
        + electricity_purchase_total
        + heat_purchase_total
        - electricity_revenue_total
        - steam_revenue_total
        - oil_revenue_total
    ), "net_annual_cost"

    # Constraint 1: Exactly one OPO facility
    model += (
        pulp.lpSum(y[p] for p in plants) == 1,
        "single_opo_facility",
    )

    # Constraint 2: Full utilization of available biomass
    for h in biomass_sources:
        model += (
            pulp.lpSum(
                x[(h, p)] for p in plants
            ) == cap[h],
            f"biomass_supply_{h}",
        )

    # Constraint 3: Biomass flows require an active facility
    for h in biomass_sources:
        for p in plants:
            model += (
                x[(h, p)] <= cap[h] * y[p],
                f"biomass_activation_{h}_{p}",
            )

    # Constraint 4: Piecewise CAPEX interpolation
    for p in plants:
        model += (
            pulp.lpSum(
                lam[p][i]
                for i in range(N_CAPEX_SEGMENTS + 1)
            ) == y[p],
            f"lambda_sum_{p}",
        )

        model += (
            q[p] == q_interp[p],
            f"capacity_interpolation_{p}",
        )

        model += (
            pulp.lpSum(
                seg[p][i]
                for i in range(N_CAPEX_SEGMENTS)
            ) == y[p],
            f"segment_selection_{p}",
        )

        model += (
            lam[p][0] <= seg[p][0],
            f"adjacency_first_{p}",
        )

        model += (
            lam[p][N_CAPEX_SEGMENTS]
            <= seg[p][N_CAPEX_SEGMENTS - 1],
            f"adjacency_last_{p}",
        )

        for i in range(1, N_CAPEX_SEGMENTS):
            model += (
                lam[p][i]
                <= seg[p][i - 1] + seg[p][i],
                f"adjacency_{p}_{i}",
            )

    # Constraint 5: Electricity balance
    for p in plants:
        model += (
            e_prod[p] + elec_buy[p]
            == d_elec[p] + elec_sell[p],
            f"electricity_balance_{p}",
        )

    # Constraint 6: Heat balance
    for p in plants:
        model += (
            h_prod[p] + heat_buy[p]
            == (
                d_heat[p]
                + pulp.lpSum(
                    steam[(p, k)] for k in clients
                )
                + steam_waste[p]
            ),
            f"heat_balance_{p}",
        )

    # Constraint 7: Steam flow activation
    for p in plants:
        for k in clients:
            model += (
                steam[(p, k)]
                <= demand[k] * y_steam[(p, k)],
                f"steam_activation_{p}_{k}",
            )

    # Constraint 8: Pipeline requires an active OPO facility
    for p in plants:
        for k in clients:
            model += (
                y_steam[(p, k)] <= y[p],
                f"pipeline_activation_{p}_{k}",
            )

    # Constraint 9: Customer steam demand limits
    for k in clients:
        model += (
            pulp.lpSum(
                steam[(p, k)] for p in plants
            ) <= demand[k],
            f"steam_demand_{k}",
        )

    # Constraint 10: Maximum steam distribution distance
    for p in plants:
        for k in clients:
            if dist_pk[(p, k)] > DIST_MAX_KM:
                model += (
                    steam[(p, k)] == 0,
                    f"steam_distance_{p}_{k}",
                )

                model += (
                    y_steam[(p, k)] == 0,
                    f"pipeline_distance_{p}_{k}",
                )

    # Solve optimization model
    solver = pulp.PULP_CBC_CMD(
        msg=SOLVER_MSG
    )

    model.solve(solver)

    status = pulp.LpStatus[model.status]

    if status != "Optimal":
        raise RuntimeError(
            "OPO optimization failed for biomass transport cost "
            f"{cost_bio:.3f} EUR/(t km). "
            f"Solver status: {status}"
        )

    # Extract optimal results
    selected = [
        p for p in plants
        if pulp.value(y[p]) > 0.5
    ]

    if len(selected) != 1:
        raise RuntimeError(
            f"Expected one selected OPO facility, found: {selected}"
        )

    selected_plant = selected[0]

    objective_value = float(
        pulp.value(model.objective)
    )

    biomass_transport_cost = float(
        pulp.value(biomass_transport_total)
    )

    total_biomass = float(
        pulp.value(q[selected_plant])
    )

    available_biomass = sum(cap.values())

    utilization_rate = (
        100.0 * total_biomass / available_biomass
        if available_biomass > 0
        else 0.0
    )

    # Weighted average biomass transport distance.
    weighted_distance = sum(
        dist_hp[(h, selected_plant)]
        * float(pulp.value(x[(h, selected_plant)]))
        for h in biomass_sources
    )

    average_distance = (
        weighted_distance / total_biomass
        if total_biomass > 0
        else 0.0
    )

    steam_sold = sum(
        float(pulp.value(steam[(selected_plant, k)]))
        for k in clients
    )

    active_clients = sum(
        pulp.value(y_steam[(selected_plant, k)]) > 0.5
        for k in clients
    )

    return {
        "Transport cost (EUR/t km)": cost_bio,
        "Selected plant": selected_plant,
        "Location type": (
            "Cooperative"
            if selected_plant in coops
            else "Industrial polygon"
        ),
        "NAC (EUR/year)": objective_value,
        "Biomass available (t/year)": (
            available_biomass / 1000.0
        ),
        "Biomass treated (t/year)": (
            total_biomass / 1000.0
        ),
        "Biomass utilization (%)": utilization_rate,
        "Average biomass transport distance (km)": (
            average_distance
        ),
        "Biomass transport cost (EUR/year)": (
            biomass_transport_cost
        ),
        "CAPEX (EUR/year)": float(
            pulp.value(capex_total)
        ),
        "OPEX (EUR/year)": float(
            pulp.value(opex_total)
        ),
        "Steam transport cost (EUR/year)": float(
            pulp.value(
                steam_transport_fixed_total
                + steam_transport_variable_total
            )
        ),
        "Electricity sold (kWh/year)": float(
            pulp.value(elec_sell[selected_plant])
        ),
        "Steam sold (kWh/year)": steam_sold,
        "Oil produced (kg/year)": float(
            pulp.value(oil_prod[selected_plant])
        ),
        "Oil revenue (EUR/year)": float(
            pulp.value(oil_revenue_total)
        ),
        "Thermal customers": active_clients,
        "Solver status": status,
    }

# Sensitivity analysis
def run_sensitivity_analysis() -> pd.DataFrame:
    """
    Execute the biomass transport cost sensitivity analysis.

    The model is solved independently for each transportation
    cost value.

    Returns
    -------
    pandas.DataFrame
        Optimal location and economic results for all
        sensitivity scenarios.
    """

    # Load territorial data
    data = load_json(DATA_FILE)

    # Load calibrated economic surrogate coefficients
    params = load_process_params()

    # Extract network data
    coops = data["cooperatives"]
    polygons = data["polygons"]
    clients = data["clients"]

    # Calculate geographical distances only once
    print("\nCalculating OPO network distances...")

    dist_hp, dist_pk = calculate_distances(
        coops,
        polygons,
        clients,
    )

    results = []

    # Run sensitivity scenarios.
    for index, cost_bio in enumerate(
        TRANSPORT_COST_RANGE,
        start=1,
    ):
        print(
            f"\nScenario {index}/{len(TRANSPORT_COST_RANGE)}"
            f" | Biomass transport cost: "
            f"{cost_bio:.3f} EUR/(t km)"
        )

        result = solve_sensitivity_scenario(
            cost_bio=float(cost_bio),
            data=data,
            params=params,
            dist_hp=dist_hp,
            dist_pk=dist_pk,
        )

        results.append(result)

        print(
            f"Optimal plant: {result['Selected plant']}"
        )

        print(
            f"NAC: {result['NAC (EUR/year)']:,.2f} EUR/year"
        )

        print(
            "Biomass treated: "
            f"{result['Biomass treated (t/year)']:,.2f} t/year"
        )

    return pd.DataFrame(results)

# Results export
def save_results(df: pd.DataFrame) -> None:
    """
    Export OPO sensitivity results to Excel, CSV, and PNG.

    The figure displays the optimal net annual cost as a
    function of biomass transportation cost.
    """

    RESULTS_FOLDER.mkdir(
        parents=True,
        exist_ok=True,
    )

    excel_file = (
        RESULTS_FOLDER
        / "opo_decentralized_partial_sensitivity.xlsx"
    )

    csv_file = (
        RESULTS_FOLDER
        / "opo_decentralized_partial_sensitivity.csv"
    )

    figure_file = (
        RESULTS_FOLDER
        / "opo_decentralized_partial_sensitivity.png"
    )

    # Export tabular results.
    df.to_excel(
        excel_file,
        index=False,
    )

    df.to_csv(
        csv_file,
        index=False,
    )

    # Plot NAC sensitivity.
    plt.figure(figsize=(9, 6))

    plt.plot(
        df["Transport cost (EUR/t km)"],
        df["NAC (EUR/year)"],
        linewidth=2,
    )

    plt.xlabel(
        "Biomass transportation cost (EUR/t km)"
    )

    plt.ylabel(
        "Net annual cost (EUR/year)"
    )

    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        figure_file,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(f"Excel: {excel_file}")
    print(f"CSV:   {csv_file}")
    print(f"PNG:   {figure_file}")

# Main
def main() -> None:
    """
    Run the complete sensitivity analysis workflow.
    """

    results_df = run_sensitivity_analysis()

    save_results(results_df)

    print(
        "\nOPO decentralized partial sensitivity analysis "
        "completed successfully."
    )

if __name__ == "__main__":
    main()