"""
CHP facility location and supply chain environmental optimization.

This script formulates and solves a mixed-integer linear programming
(MILP) model to minimize the annual carbon footprint (CF) of a
decentralized combined heat and power (CHP) facility processing
two-phase olive pomace.

The model integrates biomass availability, geodesic transportation,
process-level life cycle inventory (LCI), electricity and heat
balances, energy substitution credits, and industrial heat demand.

Process performance and LCI coefficients are obtained from
BioSTEAM-based environmental surrogate models.

Model formulation
-----------------
Objective:
    Minimize annual CF (kg CO2-eq/year).

Decision variables:
    y[p]           CHP facility installation.
    x[h,p]         Biomass transported to the facility.
    steam[p,k]     Heat supplied to industrial customers.
    y_steam[p,k]   Heat distribution connection.
    steam_waste[p] Unused heat.
    elec_sell[p]   Electricity exported.
    elec_buy[p]    Electricity purchased.
    heat_buy[p]    Heat purchased.

Main constraints:
    - Not only one facility is installed.
    - Not all available biomass is processed.
    - Biomass flows are activated by facility selection.
    - Electricity and heat balances are satisfied.
    - Industrial heat demand is not exceeded.
    - Maximum heat distribution distance is 2 km.

Inputs
------
chp_data.json
    Biomass suppliers, production, locations, customers,
    energy demand, and process parameters.

CHP environmental surrogate model
    Energy production, process demand, and LCI coefficients.

ecoinvent 3.8 consequential
    Background inventories for materials, waste treatment,
    transportation, electricity, and heat.

Outputs
-------
- Optimal CHP facility location.
- Biomass and heat distribution flows.
- Electricity and heat balances.
- Carbon footprint contributions.
- Detailed LCIA emission breakdowns.
- Excel results and contribution figures.

Notes
-----
The model uses geodesic distances rather than actual routes.
The environmental objective includes avoided energy production
through system expansion.
"""

import json 
import pulp
import pandas as pd
import scipy.stats
import numba
numba.types.bool = numba.types.bool_
import os
import numpy as np
import sys
import matplotlib.pyplot as plt
import biobuilders as biob
import bw2data as bd
import bw2calc as bc

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(PROJECT_ROOT / "code"))

np.set_printoptions(legacy=False)
from territorial_scale.transport import BaseDistance
from process_scale.CF.chp_cf_system import params_export

with (PROJECT_ROOT / "data" / "chp_data.json").open("r", encoding="utf-8") as f:
    data = json.load(f)

parameters = biob.parse_case_spec(PROJECT_ROOT / "data" / "chp_data.json")
units_params = parameters["unit_operations"]
deltaH = units_params["B-101"]["h_steam"] - units_params["B-101"]["h_water"]
ton_steam_per_kWh = 3600/deltaH/1000 # ton steam/kWh

# Load the data from system
eta_e = params_export["eta_e"]
eta_h = params_export["eta_h"]

be_a = params_export["boiler_E_a"]
be_b = params_export["boiler_E_b"]

bh_a = params_export["boiler_H_a"]
bh_b = params_export["boiler_H_b"]

oil_elec_factor = params_export["oil_elec_factor"] 
oil_heat_factor = params_export["oil_heat_factor"]

co2_uptake_perkg = params_export["co2_uptake_perkg"]
water_perkg = params_export["water_perkg"]
ash_perkg = params_export["ash_perkg"]
so2_emitted_perkg = params_export["so2_perkg"]
co2_emitted_perkg = params_export["co2_perkg"]

# Initialize the model
coops = data["cooperatives"]
plants = list(coops.keys())
clients = data["clients"]

# Biomass availability 
Cap = {h: coops[h]["Production"] * 1000 for h in coops} # kg/year

# Oil production
Oil = {p: coops[p]["Oil"] for p in plants} # ton/year

# Distances
dist_max = 2

dist_hp = {}
for h in plants:
    for p in plants:
        dist_hp[(h,p)] = BaseDistance(
            (coops[h]["Latitude"], coops[h]["Longitude"]),
            (coops[p]["Latitude"], coops[p]["Longitude"]),
            distance_method = "geodesic"
        ).get_distance()

dist_pk = {}
for p in plants:
    for k in clients:
        dist_pk[(p,k)] = BaseDistance(
            (coops[p]["Latitude"], coops[p]["Longitude"]),
            (clients[k]["Latitude"], clients[k]["Longitude"]),
            distance_method = "geodesic"
        ).get_distance()

# Model
model = pulp.LpProblem("CHP_decentralized_partial_00", pulp.LpMinimize)

# Variables
y = pulp.LpVariable.dicts("y", plants, 0, 1, cat="Binary")
x = pulp.LpVariable.dicts("x", [(h,p) for h in plants for p in plants], 0)

steam = pulp.LpVariable.dicts("steam", [(p,k) for p in plants for k in clients], 0)
y_steam = pulp.LpVariable.dicts("steam_link", [(p,k) for p in plants for k in clients], cat="Binary")
steam_waste = pulp.LpVariable.dicts("steam_waste", plants, 0)

elec_sell = pulp.LpVariable.dicts("elec_sell", plants, 0)
elec_buy = pulp.LpVariable.dicts("elec_buy", plants, lowBound=0)
heat_buy = pulp.LpVariable.dicts("heat_buy", plants, lowBound=0)

Q = {p: pulp.lpSum(x[(h, p)] for h in plants) for p in plants}

# Energy models
E_prod = {p: eta_e * Q[p] for p in plants}
H_prod = {p: eta_h * Q[p] for p in plants}

D_elec_boiler = {
    p: be_a * y[p] + be_b * Q[p] for p in plants }

D_heat_boiler = {
    p: bh_a * y[p] + bh_b * Q[p] for p in plants}

D_elec_oil = {
    p: oil_elec_factor * Oil[p] for p in plants}

D_heat_oil = {
    p: oil_heat_factor * Oil[p] for p in plants}

# Total demand
D_elec = {
    p: D_elec_boiler[p] + D_elec_oil[p]
    for p in plants
}

D_heat = {
    p: D_heat_boiler[p] + D_heat_oil[p]
    for p in plants
}

# Steam demand estimation
Dk = {k: clients[k]["Demand"] for k in clients}

# Brightway project
bd.projects.set_current("FLP_TOP_Case_study")
print("Databases:", list(bd.databases))

# Load databases
ecoinvent = bd.Database("ecoinvent-3.8-consequential")
biosphere = bd.Database("ecoinvent-3.8-biosphere")

if len(ecoinvent) == 0:
    raise RuntimeError("Ecoinvent is not correctly imported")
print("Number of activities in ecoinvent:", len(ecoinvent))

# LCI for CHP system
co2_uptake = {p: co2_uptake_perkg * Q[p] for p in plants}
water = {p: water_perkg * Q[p] for p in plants}
ash = {p: ash_perkg * Q[p] for p in plants}
so2 = {p: so2_emitted_perkg * Q[p] for p in plants}
co2_emitted = {p: co2_emitted_perkg * Q[p] for p in plants}

# Find database activities for CHP system
co2_biogenic_uptake = [
    flow for flow in biosphere
    if flow['name'] == 'Carbon dioxide, to soil or biomass stock'
    and flow['categories'] == ('soil', 'agricultural')
][0]

water_market = ecoinvent.get("b3cbd051ea6d4cf58005c19765ac1408") # kg
ash_treatment = ecoinvent.get("a63560c653c0cfc07ad6889ef5082110") # kg

co2_biogenic_emission = [
    flow for flow in biosphere
    if flow['name'] == 'Carbon dioxide, from soil or biomass stock'
    and flow['categories'] == ('air',)
][0]

so2_flow = [
    flow for flow in biosphere
    if flow['name'] == 'Sulfur dioxide'
    and flow['categories'] == ('air',)
][0]

# Create foreground database for CHP system
if "CHP_decentralized_partial_00_db" in bd.databases:
    bd.Database("CHP_decentralized_partial_00_db").delete()

foreground = bd.Database("CHP_decentralized_partial_00_db")

foreground.write({
    ("CHP_decentralized_partial_00_db", "CHP_decentralized_partial_00"): {
        "name": "Olive pomace - CHP system",
        "unit": "kg olive pomace treated",
        "exchanges": [

            # Functional unit
            {
                "input": ("CHP_decentralized_partial_00_db", "CHP_decentralized_partial_00"),
                "amount": 1,
                "type": "production"
            },

            # CO2 uptake
            {
                "input": co2_biogenic_uptake.key,
                "amount": co2_uptake_perkg,
                "type": "biosphere"
            },

            # Water
            {
                "input": water_market.key,
                "amount": water_perkg,
                "type": "technosphere",
            },

            # Ash disposal
            {
                "input": ash_treatment.key,
                "amount": ash_perkg,
                "type": "technosphere"
            },

            # SO2 emission
            {
                "input": so2_flow.key,
                "amount": so2_emitted_perkg,
                "type": "biosphere"
            },

            # CO2 emission
            {
                "input": co2_biogenic_emission.key,
                "amount": co2_emitted_perkg,
                "type": "biosphere"
            }
        ]
    }
})

# Functional unit for CHP system
functional_unit = {
    foreground.get("CHP_decentralized_partial_00"): 1
}

# LCA method for CHP system
method_chp = (
    "IPCC 2013 - biogenic CO2 0/0",
    "climate change",
    "GWP 100a"
)

print("Using method:", method_chp)

# Calculate LCA for CHP system
lca_chp = bc.LCA(functional_unit, method_chp)
lca_chp.lci()
lca_chp.lcia()
gwp_chp_perkg = lca_chp.score # kg CO2-eq/kg olive pomace

# Biomass transport impact
truck_transport = ecoinvent.get("759ff69a982a055fe123ea346ac0eda9") # ton·km
method_truck = (
    "IPCC 2013 - biogenic CO2 0/0",
    "climate change",
    "GWP 100a"
)

lca_truck = bc.LCA({truck_transport: 1}, method_truck)
lca_truck.lci()
lca_truck.lcia()
gwp_truck_pertkm = lca_truck.score # kg CO2-eq/ton·km

# Steam pipeline transport impact
pipeline_transport = ecoinvent.get("8fb613dc5e5d9073f7634514a5ca39ef") # ton·km
method_pipeline = (
    "IPCC 2013 - biogenic CO2 0/0",
    "climate change",
    "GWP 100a"
)

lca_pipeline = bc.LCA({pipeline_transport: 1}, method_pipeline)
lca_pipeline.lci()
lca_pipeline.lcia()
gwp_pipeline_pertkm = lca_pipeline.score # kg CO2-eq/ton·km

# Bought electricity (if exists) 
electricity_market = ecoinvent.get("ef278be894557ce2e0b45e68c4cd8104") # kWh
method_electricity = (
    "IPCC 2013 - biogenic CO2 0/0",
    "climate change",
    "GWP 100a"
)

lca_electricity = bc.LCA({electricity_market: 1}, method_electricity)
lca_electricity.lci()
lca_electricity.lcia()
gwp_electricity_perkWh = lca_electricity.score # kg CO2-eq/kWh

# Bought heat (if exists)
heat_market = ecoinvent.get("57e49a002d4994bfac4aa48c7d3409a2") # MJ
method_heat = (
    "IPCC 2013 - biogenic CO2 0/0",
    "climate change",
    "GWP 100a"
)

lca_heat = bc.LCA({heat_market: 1}, method_heat)
lca_heat.lci()
lca_heat.lcia()
gwp_heat_perMJ = lca_heat.score # kg CO2-eq/MJ

# OBjective function
GWP_total =(
    pulp.lpSum(gwp_chp_perkg * Q[p] for p in plants) + 

    pulp.lpSum(gwp_truck_pertkm * dist_hp[(h,p)] * (x[(h,p)]/1000) for h in plants for p in plants) + 
    pulp.lpSum(gwp_pipeline_pertkm * ton_steam_per_kWh * dist_pk[(p,k)] * steam[(p,k)] for p in plants for k in clients) +

    pulp.lpSum(gwp_electricity_perkWh * elec_buy[p] for p in plants) -
    pulp.lpSum(gwp_electricity_perkWh * elec_sell[p] for p in plants) +

    pulp.lpSum(gwp_heat_perMJ * 3.6 * heat_buy[p] for p in plants) -
    pulp.lpSum(gwp_heat_perMJ * 3.6 * steam[(p,k)] for p in plants for k in clients)
) # kg CO2-eq/year 

model += GWP_total

# Constraint 1: Not only one plant
model += pulp.lpSum(y[p] for p in plants) >= 1

# Constraint 2: It's not necessary to use all biomass
for h in plants:
    model += pulp.lpSum(x[(h,p)] for p in plants) <= Cap[h]

# Constraint 3: Activate flows
for h in plants:
    for p in plants:
        model += x[(h,p)] <= Cap[h] * y[p]

# Constraint 4: Electricity (priority + sell all excess)
for p in plants:
    model += E_prod[p] + elec_buy[p] == D_elec[p] + elec_sell[p]

# Constraint 5: Heat balance
for p in plants:
    model += H_prod[p] + heat_buy[p] == D_heat[p] + pulp.lpSum(steam[(p,k)] for k in clients) + steam_waste[p]

# Constraint 6: Steam flow activation
M_steam = max(Dk.values())

for p in plants:
    for k in clients:
        model += steam[(p,k)] <= M_steam * y_steam[(p,k)]

# Constraint 7: Pipeline only if plant exists
for p in plants:
    for k in clients:
        model += y_steam[(p,k)] <= y[p]

# Constraint 8: Demand limits
for k in clients:
    model += pulp.lpSum(steam[(p,k)] for p in plants) <= Dk[k]

# Constraint 9: Distance constraint
for p in plants:
    for k in clients:
        if dist_pk[p,k] > dist_max:
            model += steam[(p,k)] == 0
            model += y_steam[(p,k)] == 0

# Solve
model.solve()
print("Status:", pulp.LpStatus[model.status])

# Exports
TOL = 1e-6

def clean(v):
    if v is None:
        return 0
    return 0 if abs(v) < TOL else v


active_plants = [p for p in plants if clean(pulp.value(y[p])) > 0.5]
print("Active plant:", active_plants)

# Biomass flows
biomass_flows = []
total_gwp_bio_transport = 0

for h in plants:
    for p in active_plants:
        val = clean(pulp.value(x[(h,p)]))
        if val == 0:
            continue

        distance = dist_hp[(h,p)]

        impact = gwp_truck_pertkm * distance * (val/1000)
        total_gwp_bio_transport += impact

        biomass_flows.append({
            "Origin": h,
            "Destination plant": p,
            "Biomass flow (kg/year)": val,
            "Distance (km)": distance,
            "Transport impact (kg CO2-eq/year)": impact,
            "Impact per ton-km": (impact / ((val/1000) * distance) if distance > 0 else 0)
        })

biomass_flows_df = pd.DataFrame(biomass_flows)

# Electricity
elec_data = []

total_gwp_electricity_buy = 0
total_gwp_electricity_credit = 0

for p in active_plants:
    Qp = clean(pulp.value(Q[p]))

    produced = eta_e * Qp
    consumed = pulp.value(D_elec[p])
    sold = pulp.value(elec_sell[p])
    bought = pulp.value(elec_buy[p])

    impact_buy = bought * gwp_electricity_perkWh
    impact_credit = sold * gwp_electricity_perkWh

    total_gwp_electricity_buy += impact_buy
    total_gwp_electricity_credit += impact_credit

    elec_data.append({
        "Plant": p,
        "Produced (kWh/year)": produced,
        "Consumed (kWh/year)": consumed,
        "Sold (kWh/year)": sold,
        "Bought (kWh/year)": bought,
        "Impact_buy": impact_buy,
        "Impact_credit": impact_credit,
    })

elec_df = pd.DataFrame(elec_data)

# Steam theoretical
steam_theoretical = []

for p in plants:
    for k in clients:
        steam_theoretical.append({
            "Plant": p,
            "Client": k,
            "Distance (km)": dist_pk[(p,k)],
            "Demand (kWh/year)": Dk[k]
        })

steam_theoretical_df = pd.DataFrame(steam_theoretical)

# Steam flows
steam_flows = []

total_gwp_pipeline = 0
total_gwp_heat_buy = 0
total_gwp_heat_credit = 0

for p in active_plants:
    Qp = clean(pulp.value(Q[p]))

    produced = eta_h * Qp
    consumed = pulp.value(D_heat[p])
    bought = pulp.value(heat_buy[p])

    heat_impact_buy = bought * gwp_heat_perMJ * 3.6
    total_gwp_heat_buy += heat_impact_buy

    for k in clients:
        val = clean(pulp.value(steam[(p,k)]))
        if val == 0:
            continue

        distance = dist_pk[(p,k)]

        pipeline_impact = gwp_pipeline_pertkm * ton_steam_per_kWh * distance * val
        total_gwp_pipeline += pipeline_impact

        heat_credit = val * gwp_heat_perMJ * 3.6
        total_gwp_heat_credit += heat_credit

        steam_flows.append({
            "Plant": p,
            "Client": k,
            "Produced heat (kWh/year)": produced,
            "Consumed heat (kWh/year)": consumed,
            "Bought heat (kWh/year)": bought,
            "Steam sold (kWh/year)": val,
            "Distance (km)": distance,
            "Pipeline built": pulp.value(y_steam[(p,k)]),
            "Pipeline impact": pipeline_impact,
            "Heat credit": heat_credit,
        })

steam_df = pd.DataFrame(steam_flows)

# GWP summary
total_gwp_chp = sum(
    gwp_chp_perkg * clean(pulp.value(Q[p]))
    for p in active_plants
)

gwp_df = pd.DataFrame({
    "Contribution": [
        "CHP",
        "Biomass transport",
        "Steam transport",
        "Electricity buy",
        "Electricity credit",
        "Heat buy",
        "Heat credit",
        "TOTAL"
    ],
    "kg CO2-eq/year": [
        total_gwp_chp,
        total_gwp_bio_transport,
        total_gwp_pipeline,
        total_gwp_electricity_buy,
        -total_gwp_electricity_credit,
        total_gwp_heat_buy,
        -total_gwp_heat_credit,
        clean(pulp.value(model.objective))
    ]
})

# Top contributors
top_processes = []

# CHP
for p in active_plants:
    Qp = clean(pulp.value(Q[p]))
    if Qp > 0:
        top_processes.append({
            "Process": f"CHP {p}",
            "Impact": gwp_chp_perkg * Qp
        })

# Biomass
for h in plants:
    for p in active_plants:
        val = clean(pulp.value(x[(h,p)]))
        if val > 0:
            top_processes.append({
                "Process": f"Transport {h}->{p}",
                "Impact": gwp_truck_pertkm * dist_hp[(h,p)] * (val/1000)
            })

# Steam
for p in active_plants:
    for k in clients:
        val = clean(pulp.value(steam[(p,k)]))
        if val > 0:
            top_processes.append({
                "Process": f"Pipeline {p}->{k}",
                "Impact": gwp_pipeline_pertkm * ton_steam_per_kWh * dist_pk[(p,k)] * val
            })

# Electricity
for p in active_plants:
    val = clean(pulp.value(elec_buy[p]))
    if val > 0:
        top_processes.append({
            "Process": f"Electricity market {p}",
            "Impact": val * gwp_electricity_perkWh
        })

top_process_df = pd.DataFrame(top_processes).sort_values(by="Impact", ascending=False)

# Export
results_folder = (PROJECT_ROOT / "results" / "chp" / "CF" / "0_0" / "decentralized" / "partial")
results_folder.mkdir(parents=True, exist_ok=True)

with pd.ExcelWriter(results_folder / "chp_decentralized_partial_00_milp.xlsx") as writer:
    pd.DataFrame({"Active plant": active_plants}).to_excel(writer, sheet_name="Plant", index=False)
    biomass_flows_df.to_excel(writer, sheet_name="Biomass", index=False)
    steam_df.to_excel(writer, sheet_name="Steam", index=False)
    elec_df.to_excel(writer, sheet_name="Electricity", index=False)
    gwp_df.to_excel(writer, sheet_name="GWP", index=False)
    top_process_df.to_excel(writer, sheet_name="Top", index=False)

# Plot
plt.figure(figsize=(8,5))
plt.barh(top_process_df["Process"].head(10), top_process_df["Impact"].head(10))
plt.gca().invert_yaxis()
plt.tight_layout()

plt.savefig(results_folder / "chp_decentralized_partial_00_contributions.png", dpi=300)

# Breackdowns
def get_impact(activity, amount, method):
    fu = {activity: amount}
    lca_temp = bc.LCA(fu, method)
    lca_temp.lci()
    lca_temp.lcia()
    return lca_temp.score

def get_emission_breakdown(activity, amount, method):
    fu = {activity: amount}
    lca_temp = bc.LCA(fu, method)
    lca_temp.lci()
    lca_temp.lcia()
    
    method_data = dict(bd.Method(method).load())
    
    results = []
    
    for flow, index in lca_temp.biosphere_dict.items():
        emission_amount = lca_temp.inventory[index, :].sum()

        if abs(emission_amount) < 1e-12:
            continue
        
        cf = method_data.get(flow, 0)
        impact = emission_amount * cf
        
        flow_node = bd.get_activity(flow)
        
        results.append({
            "Flow": flow_node["name"],
            "Category": flow_node.get("categories"),
            "Amount": emission_amount,
            "CF": cf,
            "Impact": impact
        })
    
    if not results:
        return pd.DataFrame(columns=["Flow", "Category", "Amount", "CF", "Impact"])
    
    df = pd.DataFrame(results)

    df = df[df["Impact"].abs() > 1e-12]
    df = df.sort_values(by="Impact", ascending=False)
    
    return df

# CHP activity breackdown
chp_activity = foreground.get("CHP_decentralized_partial_00")
Q_active = sum(clean(pulp.value(Q[p])) for p in active_plants)

chp_breakdown_df = get_emission_breakdown(
    chp_activity,
    Q_active,
    method_chp
)

print(chp_breakdown_df.head(10))

# Electricity breakdown (if used)
elec_breakdowns = {}

for p in active_plants:
    bought = clean(pulp.value(elec_buy[p]))
    if bought > 0:
        elec_breakdowns[p] = get_emission_breakdown(
            electricity_market,
            bought,
            method_electricity
        )

# Heat breakdown (if used)
heat_breakdowns = {}

for p in active_plants:
    bought = clean(pulp.value(heat_buy[p]))
    if bought > 0:
        heat_breakdowns[p] = get_emission_breakdown(
            heat_market,
            bought * 3.6,  # kWh → MJ
            method_heat
        )

# Full CHP
def get_system_breakdown(lca, method):

    method_data = dict(bd.Method(method).load())
    results = []

    for flow, index in lca.biosphere_dict.items():
        amount = lca.inventory[index, :].sum()

        if abs(amount) < 1e-12:
            continue

        cf = method_data.get(flow, 0)
        impact = amount * cf

        flow_node = bd.get_activity(flow)

        results.append({
            "Flow": flow_node["name"],
            "Category": flow_node.get("categories"),
            "Amount": amount,
            "CF": cf,
            "Impact": impact
        })

    df = pd.DataFrame(results)
    df = df[df["Impact"].abs() > 1e-12]
    df = df.sort_values(by="Impact", ascending=False)

    return df

# Run system LCA scaled
lca_scaled = bc.LCA({chp_activity: Q_active}, method_chp)
lca_scaled.lci()
lca_scaled.lcia()

system_breakdown_df = get_system_breakdown(lca_scaled, method_chp)

# Biomass transport breakdown
biomass_transport_breakdown = {}

for h in plants:
    for p in active_plants:

        val = clean(pulp.value(x[(h,p)]))
        if val == 0:
            continue

        ton_km = (val / 1000) * dist_hp[(h,p)]
        key = f"Truck_{h}_to_{p}"

        biomass_transport_breakdown[key] = get_emission_breakdown(
            truck_transport,
            ton_km,
            method_truck
        )

# Steam transport breakdown
pipeline_breakdown = {}

for p in active_plants:
    for k in clients:

        val = clean(pulp.value(steam[(p,k)]))
        if val == 0:
            continue

        ton_km = ton_steam_per_kWh * val * dist_pk[(p,k)]
        key = f"Pipe_{p}_to_{k}"

        pipeline_breakdown[key] = get_emission_breakdown(
            pipeline_transport,
            ton_km,
            method_pipeline
        )

# Electricity breakdown
electricity_breakdown = []

for p in active_plants:

    buy = clean(pulp.value(elec_buy[p]))
    sell = clean(pulp.value(elec_sell[p]))

    # BUY
    if buy > 0:
        df = get_emission_breakdown(
            electricity_market,
            buy,
            method_electricity
        )
        df["Type"] = "Buy"
        df["Plant"] = p
        electricity_breakdown.append(df)

    # Sell
    if sell > 0:
        df = get_emission_breakdown(
            electricity_market,
            sell,
            method_electricity
        )
        df["Impact"] = -df["Impact"]   # crédito
        df["Type"] = "Sell"
        df["Plant"] = p
        electricity_breakdown.append(df)

if electricity_breakdown:
    electricity_breakdown_df = pd.concat(electricity_breakdown, ignore_index=True)
else:
    electricity_breakdown_df = pd.DataFrame()

# Heat breakdown
heat_breakdown = []

for p in active_plants:

    buy = clean(pulp.value(heat_buy[p]))
    sell_total = sum(clean(pulp.value(steam[(p,k)])) for k in clients)

    # Buy
    if buy > 0:
        df = get_emission_breakdown(
            heat_market,
            buy * 3.6,
            method_heat
        )
        df["Type"] = "Buy"
        df["Plant"] = p
        heat_breakdown.append(df)

    # Sell
    if sell_total > 0:
        df = get_emission_breakdown(
            heat_market,
            sell_total * 3.6,
            method_heat
        )
        df["Impact"] = -df["Impact"]
        df["Type"] = "Sell"
        df["Plant"] = p
        heat_breakdown.append(df)

if heat_breakdown:
    heat_breakdown_df = pd.concat(heat_breakdown, ignore_index=True)
else:
    heat_breakdown_df = pd.DataFrame()

# Export
analysis_file = (results_folder / "chp_decentralized_partial_00_cf_breakdown.xlsx")

with pd.ExcelWriter(analysis_file) as writer:

    # CHP
    chp_breakdown_df.to_excel(writer, sheet_name="CHP_breakdown", index=False)
    system_breakdown_df.to_excel(writer, sheet_name="CHP_system", index=False)

    # Electricity
    if not electricity_breakdown_df.empty:
        electricity_breakdown_df.to_excel(writer, sheet_name="Electricity_breakdown", index=False)

    # Heat
    if not heat_breakdown_df.empty:
        heat_breakdown_df.to_excel(writer, sheet_name="Heat_breakdown", index=False)

    # Truck transport 
    for key, df in biomass_transport_breakdown.items():
        df.to_excel(writer, sheet_name=key[:30], index=False)

    # Pipeline transport 
    for key, df in pipeline_breakdown.items():
        df.to_excel(writer, sheet_name=key[:30], index=False)

# Visualization
plt.figure(figsize=(8,5))
plt.barh(
    chp_breakdown_df["Flow"].head(10),
    chp_breakdown_df["Impact"].head(10)
)

plt.xlabel("kg CO2-eq/year")
plt.title("CHP emission breakdown (Supply model)")
plt.gca().invert_yaxis()
plt.tight_layout()

plt.savefig(results_folder / "decentralized_partial_00_chp_breakdown.png", dpi=300)
plt.close()