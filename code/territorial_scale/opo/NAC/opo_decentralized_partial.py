
"""
OPO facility location and supply chain economic optimization.

This script formulates and solves a mixed-integer linear programming
(MILP) model to optimize the location and operation of a centralized
oil extraction and combined heat and power (OPO) facility for the
valorization of two-phase olive pomace.

The model integrates biomass availability, transportation costs,
process performance, capital expenditure (CAPEX), operating
expenditure (OPEX), oil recovery, electricity generation, and heat
distribution to industrial customers.

Process performance and techno-economic parameters are represented
using surrogate models developed from BioSTEAM simulations.

The objective is to minimize the net annual cost (NAC), accounting
for annualized investment and operating costs, biomass and steam
transportation costs, energy purchases, and revenues from oil,
electricity, and heat sales.

Model formulation
-----------------

Objective function:
    Minimize NAC = Total annual costs - Total annual revenues

Decision variables:
    y[p]           Binary variable indicating facility installation.
    x[h,p]         Biomass transported from supplier h to plant p.
    steam[p,k]     Heat supplied from plant p to customer k.
    y_steam[p,k]   Binary variable indicating pipeline installation.
    steam_waste[p] Unused heat.
    elec_sell[p]   Electricity exported to the grid.
    elec_buy[p]    Electricity purchased from the grid.
    heat_buy[p]    Heat purchased for process requirements.

Main constraints:
    - Not only one OPO facility is installed.
    - Not all available biomass must be processed.
    - Biomass flows are allowed only to the selected facility.
    - Candidate facility locations include cooperatives and
      industrial parks.
    - Electricity and heat balances must be satisfied.
    - Heat supply cannot exceed customer demand.
    - Heat distribution is restricted by a maximum distance.
    - Pipelines can only connect customers to the selected facility.
    - CAPEX is approximated using piecewise linear interpolation.

Inputs
------
opo_data.json
    Cooperative locations, biomass availability, olive oil
    production, industrial park locations, industrial customer
    locations, heat demand, and product and energy prices.

OPO surrogate model parameters
    Regression coefficients for oil recovery, electricity and
    heat production, process energy demand, annualized CAPEX,
    and annual OPEX.

Model assumptions
-----------------
- A single centralized OPO facility is selected.
- Candidate facility locations include cooperatives and
  industrial parks.
- All available biomass is processed.
- Biomass transportation distances are calculated geodesically.
- Biomass transportation cost is 0.05 €/t·km.
- Maximum heat distribution distance is 2 km.
- Heat distribution includes fixed pipeline investment costs
  and variable transportation costs.
- Electricity and heat can be purchased to satisfy demand.
- Surplus electricity can be exported to the grid.
- Heat can be sold to industrial customers or remain unused.
- Oil recovered from olive pomace is sold as a product.
- Additional electricity and heat demand associated with
  olive oil production is included at cooperative locations.
- Industrial parks have no associated olive oil mill demand.

Outputs
-------
- Optimal OPO facility location.
- Biomass transportation flows and associated costs.
- Oil production and sales revenue.
- Electricity production, consumption, purchases, and sales.
- Heat distribution flows and pipeline connections.
- Annualized CAPEX, OPEX, transportation costs, and revenues.
- Net annual cost of the optimized supply chain.
- Comparison between nonlinear and interpolated CAPEX.
- CAPEX piecewise linearization figure.
- Excel workbook containing detailed optimization results.

Notes
-----
The nonlinear CAPEX function is approximated using 30 uniform
segments and a lambda-based piecewise linear formulation with
binary segment-selection variables.

The optimization uses the PuLP mathematical programming framework.

The model assumes geodesic distances rather than actual road
or pipeline routes.

The model includes the economic value of recovered oil, which
distinguishes the OPO configuration from direct CHP valorization.
"""

import json
import pulp
import pandas as pd
import numpy as np
import sys
import matplotlib.pyplot as plt

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT / "code"))

from territorial_scale.transport import (BaseDistance, TruckTransportationCost, PipelineTransportationCost)
from process_scale.NAC.opo_nac_system import params_export

with (PROJECT_ROOT / "data" / "opo_data.json").open("r", encoding="utf-8") as f:
    data = json.load(f)

# Load the data from system
eta_e = params_export["eta_e"]
eta_h = params_export["eta_h"]
eta_oil = params_export["eta_oil"]

pe_a = params_export["process_E_a"]
pe_b = params_export["process_E_b"]

ph_a = params_export["process_H_a"]
ph_b = params_export["process_H_b"]

olive_oil_elec_factor = params_export["olive_oil_elec_factor"] 
olive_oil_heat_factor = params_export["olive_oil_heat_factor"]

a_capex = params_export["capex_a"]
b_capex = params_export["capex_b"]

a_opex = params_export["opex_a"]
b_opex = params_export["opex_b"]

# Initialize the model
coops = data["cooperatives"]
polygons = data["polygons"]
clients = data["clients"]

plants = list(coops.keys()) + list(polygons.keys())
biomass_sources = list(coops.keys())

# Biomass availability 
Cap = {h: coops[h]["Production"] * 1000 for h in coops} # kg/year

# Oil production
Oil = {h: coops[h]["Oil"] for h in coops} # ton/year

# Distances
dist_max = 2

def coords(p):
    if p in coops:
        return(coops[p]["Latitude"], coops[p]["Longitude"])
    else:
        return(polygons[p]["Latitude"], polygons[p]["Longitude"])

dist_hp = {}
for h in biomass_sources:
    for p in plants:
        dist_hp[(h,p)] = BaseDistance(
            coords(h), coords(p), "geodesic"
        ).get_distance()

dist_pk = {}
for p in plants:
    for k in clients:
        dist_pk[(p,k)] = BaseDistance(
            coords(p),
            (clients[k]["Latitude"], clients[k]["Longitude"]),
            "geodesic"
        ).get_distance()

# Biomass transport cost
transport_cost_bio = {}

for h in biomass_sources:
    for p in plants:
        tc = TruckTransportationCost(
            coords(h), coords(p), "geodesic",
            cost_per_ton_km = 0.05
        )
        transport_cost_bio[(h,p)] = tc.cost_per_ton()

# Steam transport cost
steam_cost_fixed = {}
steam_cost_var = {}

for p in plants:
    for k in clients:
        tc = PipelineTransportationCost(
            coords(p),
            (clients[k]["Latitude"], clients[k]["Longitude"]),
            "geodesic",
            capex_per_km = 50000,
            loss_cost_per_kwh_km = 0.02
        )
        steam_cost_fixed[(p,k)] = tc.capex_per_connection()
        steam_cost_var[(p,k)] = tc.opex_per_kWh_km()

# Model
model = pulp.LpProblem("OPO_decentralized_partial", pulp.LpMinimize)

# Variables
y = pulp.LpVariable.dicts("y", plants, 0, 1, cat="Binary")
x = pulp.LpVariable.dicts("x", [(h,p) for h in biomass_sources for p in plants], 0)

steam = pulp.LpVariable.dicts("steam", [(p,k) for p in plants for k in clients], 0)
y_steam = pulp.LpVariable.dicts("steam_link", [(p,k) for p in plants for k in clients], cat="Binary")
steam_waste = pulp.LpVariable.dicts("steam_waste", plants, 0)

elec_sell = pulp.LpVariable.dicts("elec_sell", plants, 0)
elec_buy = pulp.LpVariable.dicts("elec_buy", plants, lowBound=0)
heat_buy = pulp.LpVariable.dicts("heat_buy", plants, lowBound=0)

Q = {p: pulp.lpSum(x[(h,p)] for h in biomass_sources) for p in plants}

# Energy and product production
E_prod = {p: eta_e * Q[p] for p in plants}
H_prod = {p: eta_h * Q[p] for p in plants}
Oil_prod = {p: eta_oil * Q[p] for p in plants}

# Process demand
D_elec_process = {
    p: pe_a * y[p] + pe_b * Q[p] for p in plants }

D_heat_process = {
    p: ph_a * y[p] + ph_b * Q[p] for p in plants}

D_elec_oil = {
    p: olive_oil_elec_factor * Oil[p] if p in coops else 0 for p in plants}

D_heat_oil = {
    p: olive_oil_heat_factor * Oil[p] if p in coops else 0 for p in plants}

# Total demand
is_coop = {p: 1 if p in coops else 0 for p in plants}

D_elec = {
    p: D_elec_process[p] + is_coop[p] * D_elec_oil[p] 
    for p in plants
}

D_heat = {
    p: D_heat_process[p] + is_coop[p] * D_heat_oil[p]
    for p in plants
}

# CAPEX λ-formulation
n_segments = 30
Q_max = sum(Cap.values())

Qb = np.linspace(0, Q_max, n_segments + 1)
Cb = a_capex * Qb**b_capex

# λ variables
lam = pulp.LpVariable.dicts(
    "lambda",
    (plants, range(n_segments + 1)),
    lowBound=0
)

seg = pulp.LpVariable.dicts(
    "seg",
    (plants, range(n_segments)),
    cat="Binary"
)

# CAPEX linearizado
CAPEX_lin = {
    p: pulp.lpSum(Cb[i] * lam[p][i] for i in range(n_segments + 1))
    for p in plants
}

Q_interp = {
    p: pulp.lpSum(Qb[i] * lam[p][i] for i in range(n_segments + 1))
    for p in plants
}

# OPEX lineal
OPEX_lin = {
    p: a_opex * y[p] + b_opex * Q[p]
    for p in plants
}

# Prices
pi_e = data["stream_prices"]["Electricity"]
pi_h = data["stream_prices"]["Steam"]
pi_oil = data["stream_prices"]["Oil"]

# Steam demand estimation
Dk = {k: clients[k]["Demand"] for k in clients}

# Objective function
model += (
    pulp.lpSum(CAPEX_lin[p] for p in plants) +
    pulp.lpSum(OPEX_lin[p] for p in plants) +

    pulp.lpSum((transport_cost_bio[(h,p)]/1000) * x[(h,p)] for h in biomass_sources for p in plants) +

    pulp.lpSum(steam_cost_fixed[(p,k)] * y_steam[(p,k)] for p in plants for k in clients) +
    pulp.lpSum(steam_cost_var[(p,k)] * steam[(p,k)] for p in plants for k in clients) +

    pulp.lpSum(pi_e * elec_buy[p] for p in plants) -
    pulp.lpSum(pi_e * elec_sell[p] for p in plants) +

    pulp.lpSum(pi_h * heat_buy[p] for p in plants for k in clients) -
    pulp.lpSum(pi_h * steam[(p,k)] for p in plants for k in clients) -

    pulp.lpSum(pi_oil * Oil_prod[p] for p in plants)
)

# Constraint 1: Not only one plant
model += pulp.lpSum(y[p] for p in plants) >= 1

# Constraint 2: It's not necessary to use all biomass
for h in biomass_sources:
    model += pulp.lpSum(x[(h,p)] for p in plants) <= Cap[h]

# Constraint 3: Activate flows
for h in biomass_sources:
    for p in plants:
        model += x[(h,p)] <= Cap[h] * y[p]

# Constraint 4: λ variable
for p in plants:
    model += pulp.lpSum(lam[p][i] for i in range(n_segments + 1)) == y[p]
    model += Q[p] == Q_interp[p]

    for i in range(n_segments + 1):
        if i > 0:
            model += lam[p][i] <= seg[p][i-1]
        if i < n_segments:
            model += lam[p][i] <= seg[p][i]

    model += pulp.lpSum(seg[p][i] for i in range(n_segments)) == y[p]

# Constraint 5: Electricity (priority + sell all excess)
for p in plants:
    model += E_prod[p] + elec_buy[p] == D_elec[p] + elec_sell[p]

# Constraint 6: Heat balance
for p in plants:
    model += H_prod[p] + heat_buy[p] == D_heat[p] + pulp.lpSum(steam[(p,k)] for k in clients) + steam_waste[p]

# Constraint 7: Steam flow activation
M_steam = max(Dk.values())

for p in plants:
    for k in clients:
        model += steam[(p,k)] <= M_steam * y_steam[(p,k)]

# Constraint 8: Pipeline only if plant exists
for p in plants:
    for k in clients:
        model += y_steam[(p,k)] <= y[p]

# Constraint 9: Demand limits
for k in clients:
    model += pulp.lpSum(steam[(p,k)] for p in plants) <= Dk[k]

# Constraint 10: Distance constraint
for p in plants:
    for k in clients:
        if dist_pk[p,k] > dist_max:
            model += steam[(p,k)] == 0
            model += y_steam[(p,k)] == 0

# Solve
model.solve()
print("Status:", pulp.LpStatus[model.status])

# linealization comprobation 
rows = []

for p in plants:
    if y[p].value() > 0.5:

        Qopt = pulp.value(Q[p])
        real = a_capex * Qopt**b_capex
        approx = pulp.value(CAPEX_lin[p])

        rows.append({
            "Plant": p,
            "Q_opt": Qopt,
            "CAPEX_real": real,
            "CAPEX_interp": approx,
            "Ratio": approx / real if real > 0 else np.nan
        })

df = pd.DataFrame(rows)
print(df)

# Graphic CAPEX linearization
results_folder = PROJECT_ROOT / "results" / "opo" / "NAC" / "decentralized" / "partial"
results_folder.mkdir(parents=True, exist_ok=True)

Q_plot = np.linspace(0, Q_max, 1000)
CAPEX_real_plot = a_capex * (Q_plot ** b_capex)

plt.figure(figsize=(10,6))

plt.plot(
    Q_plot,
    CAPEX_real_plot,
    label="Real CAPEX",
    linewidth=3
)

plt.plot(
    Qb,
    Cb,
    "--o",
    label="SOS2 breakpoints",
    linewidth=2,
    markersize=5
)

for i in range(n_segments):

    plt.plot(
        [Qb[i], Qb[i+1]],
        [Cb[i], Cb[i+1]],
        linewidth=2
    )

for p in plants:

    if y[p].value() > 0.5:

        Qopt = Q[p].value()

        CAPEX_real_opt = a_capex * (Qopt ** b_capex)

        CAPEX_lin_opt = pulp.value(CAPEX_lin[p])

        plt.scatter(
            Qopt,
            CAPEX_real_opt,
            s=120,
            marker="o",
            label="Real optimum"
        )

        plt.scatter(
            Qopt,
            CAPEX_lin_opt,
            s=120,
            marker="x",
            label="Interpolated optimum"
        )

plt.xlabel("Biomass flow Q (kg/year)")
plt.ylabel("CAPEX (€)")
plt.title("CAPEX linearization - SOS2 interpolation")

plt.grid(True)
plt.legend()

plt.tight_layout()
plt.savefig(results_folder / "opo_decentralized_partial_linearization.png", dpi=300)

# Exports
selected_plants = [p for p in plants if pulp.value(y[p]) > 0.5]

# Biomass flows
biomass_flows = []
total_transport_bio = 0

for h in biomass_sources:
    for p in plants:
        val = pulp.value(x[(h,p)])
        if val and val > 0:
            cost = transport_cost_bio[(h,p)] * (val/1000)
            total_transport_bio += cost

            biomass_flows.append({
                "Origin": h,
                "Destination plant": p,
                "Biomass flow (kg/year)": val,
                "Distance (km)": dist_hp[(h,p)],
                "Transport cost (€/year)": cost
            })

biomass_flows_df = pd.DataFrame(biomass_flows)

# Oil sales
oil_data = []
total_oil_revenue = 0

for p in selected_plants:
    Qp = pulp.value(Q[p])
    if Qp is None:
        continue

    oil = eta_oil * Qp
    revenue = oil * pi_oil

    total_oil_revenue += revenue

    oil_data.append({
        "Plant": p,
        "Oil production (kg/year)": oil,
        "Revenue (€)": revenue
    })

oil_df = pd.DataFrame(oil_data)

# Electricity sales
elec_data = []
total_elec_revenue = 0

for p in selected_plants:
    Qp = pulp.value(Q[p])
    if Qp is None:
        continue

    produced = eta_e * Qp
    consumed = pulp.value(D_elec[p])

    sold = pulp.value(elec_sell[p])
    bought = pulp.value(elec_buy[p])

    revenue = (sold - bought) * pi_e
    total_elec_revenue += revenue

    elec_data.append({
            "Plant": p,
            "Produced (kWh/year)": produced,
            "Consumed (kWh/year)": consumed,
            "Sold (kWh/year)": sold,
            "Bought (kWh/year)": bought,
            "Net revenue (€/year)": revenue
    })

elec_df = pd.DataFrame(elec_data)

# Steam transport theoretical
steam_theoretical = []
for p in plants:
    for k in clients:
        distance = dist_pk[(p,k)]
        demand = Dk[k]

        steam_theoretical.append({
            "Plant": p,
            "Client": k,
            "Distance (km)": distance,
            "Demand (kWh/year)": demand,

        })

steam_theoretical_df = pd.DataFrame(steam_theoretical)

# Steam flows
steam_flows = []
total_steam_revenue = 0
total_transport_steam_var = 0
total_transport_steam_fixed = 0

for p in plants:
    Qp = pulp.value(Q[p])
    if Qp is None:
        continue

    produced = eta_h * Qp
    consumed = pulp.value(D_heat[p])
    bought = pulp.value(heat_buy[p])

    for k in clients:
        val = pulp.value(steam[(p,k)])
        if val and val > 0:

            revenue = val * pi_h
            total_steam_revenue += revenue

            total_transport_steam_var += steam_cost_var[(p,k)] * val
            total_transport_steam_fixed += steam_cost_fixed[(p,k)] * pulp.value(y_steam[(p,k)])

            steam_flows.append({
                "Plant": p,
                "Client": k,
                "Produced heat (kWh/year)": produced,
                "Consumed heat (kWh/year)": consumed,
                "Bought heat (kWh/year)": bought,
                "Steam sold (kWh/year)": val,
                "Distance (km)": dist_pk[(p,k)],
                "Pipeline built": pulp.value(y_steam[(p,k)]),
                "Revenue (€/year)": revenue
            })

steam_df = pd.DataFrame(steam_flows)

# CAPEX and OPEX
total_capex = sum(pulp.value(CAPEX_lin[p]) for p in plants)
total_opex = sum(pulp.value(OPEX_lin[p]) for p in plants)

# Economic summary
total_revenue = total_elec_revenue + total_steam_revenue + total_oil_revenue
total_transport = total_transport_bio + total_transport_steam_var + total_transport_steam_fixed

costs_df = pd.DataFrame({
    "Metric": [
        "CAPEX annualized",
        "OPEX annual",
        "Biomass transport cost",
        "Steam transport cost (fixed)",
        "Steam transport cost (variable)",
        "Total transport cost",
        "Oil revenue",
        "Electricity revenue",
        "Steam revenue",
        "Total revenue",
        "Objective function value"
    ],
    "Value": [
        total_capex,
        total_opex,
        total_transport_bio,
        total_transport_steam_fixed,
        total_transport_steam_var,
        total_transport,
        total_oil_revenue,
        total_elec_revenue,
        total_steam_revenue,
        total_revenue,
        pulp.value(model.objective)
    ],
    "Units": ["€/year"]*11
})

# Excel
with pd.ExcelWriter(results_folder / "opo_decentralized_partial_milp.xlsx") as writer:
    pd.DataFrame({"Selected plant": selected_plants}).to_excel(writer, sheet_name="Plant_location", index=False)
    biomass_flows_df.to_excel(writer, sheet_name="Biomass_flows", index=False)
    steam_theoretical_df.to_excel(writer, sheet_name="Steam_transport_theoretical", index=False)
    oil_df.to_excel(writer, sheet_name="Oil", index=False)
    steam_df.to_excel(writer, sheet_name="Steam_flows", index=False)
    elec_df.to_excel(writer, sheet_name="Electricity_sales", index=False)
    costs_df.to_excel(writer, sheet_name="Cost_summary", index=False)

print("\nResults exported to Excel")