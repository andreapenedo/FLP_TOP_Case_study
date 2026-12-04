
"""
CHP process simulation and surrogate model development.

This script simulates the combined heat and power (CHP) valorization
of two-phase olive pomace using BioSTEAM and BioBuilders. The process
includes biomass drying, milling, pelletization, and combustion for
electricity and heat generation.

The process is evaluated across a range of biomass processing
capacities to estimate mass and energy balances, capital expenditure
(CAPEX), and operating expenditure (OPEX). Regression models are
fitted to the simulation results to represent process performance
as a function of processing capacity.

The resulting surrogate models are used as inputs to the
facility location and supply chain optimization model (FLP).

Surrogate models
----------------
Electricity production:
    E_prod = eta_e * Q

Heat production:
    H_prod = eta_h * Q

Electricity demand:
    E_boiler = a_E + b_E * Q

Heat demand:
    H_boiler = a_H + b_H * Q

Annualized CAPEX:
    CAPEX = a_capex * Q ** b_capex

Annual OPEX:
    OPEX = a_opex + b_opex * Q

where Q is the annual biomass processing capacity (kg/year),
energy quantities are expressed in kWh/year, and costs in €/year.

Inputs
------
chp_data.json
    Process parameters, biomass composition, operating conditions,
    techno-economic assumptions, and capacity range.

Outputs
-------
- Simulation results and fitted surrogate model parameters.
- Regression figures for energy production, energy demand,
  CAPEX, and OPEX.
- Process mass balance and flow diagram.
- JSON file containing surrogate model coefficients for FLP.

Notes
-----
The surrogate models are calibrated within the specified capacity
range and should not be extrapolated without further validation.

The mass balance and process diagram correspond to the final
capacity evaluated in the simulation loop.
"""

import numpy as np
import pandas as pd
import biosteam as bst
import biobuilders as biob
import os
import json
import matplotlib.pyplot as plt

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "code"))

from unit_operations.spray_dryer import SprayDryer
from unit_operations.ball_mill import BallMill
from unit_operations.pelletizer import PelletMill
from unit_operations.biomass_CHP import BiomassCHP

from tea.capex import calculate_capex
from tea.opex import opex

from scipy.optimize import curve_fit
from warnings import filterwarnings ; filterwarnings('ignore')

# Load data
parameters = biob.parse_case_spec(PROJECT_ROOT / "data" / "chp_data.json")
units_params = parameters["unit_operations"]
tea_params = parameters["techno_economic"]
capacity_data = parameters["capacity_range"]
prices = parameters["stream_prices"]

Q_min = capacity_data["Q_min"]
Q_max = capacity_data["Q_max"]
n_points = capacity_data["n_points"]
hrs = tea_params["Operating_Hours"]

Q_values = np.linspace(Q_min, Q_max, n_points)

# Oil factors
oil_elec_factor = 288000 / 1600 # kWh / ton olive oil
oil_heat_factor = 336000 / 1600 # kWh / ton olive oil

# Chemicals
Lignin_Fiber = bst.Chemical(
    ID = "Lignin_Fiber",
    MW = 1.0,               # g/mol
    phase = 's',             
    Cp = 2.088,             # kJ/(kg*k)     same as cellulose
    rho = 1100.0,           # kg/m3         same as cellulose
    search_db = False
)

Lipids = bst.Chemical(
    ID = "Lipids",
    MW = 1,
    phase = 's',
    rho = 920,                  # kg/m3 is a generic reference based on the vegetable fats and oils of the olive pomace
    Cp = 1.364,                 # kJ/(kg·K) same as cellulose: https://link.springer.com/article/10.1007/s10853-013-7815-6
    search_db = False
)

Protein = bst.Chemical(
    ID = "Protein", 
    MW = 1, 
    phase = 's',  
    rho = 1350,         # 1350 kg/m3 is a generic reference value for proteins  https://doi.org/10.1110/ps.04688204 
    Cp = 1.364,         # kJ(kg*K) same as cellulose https://link.springer.com/article/10.1007/s10853-013-7815-6
    search_db = False
)

Carbohydrates = bst.Chemical(
    ID = "Carbohydrates",
    MW = 1,
    phase = 's',
    rho = 1500,                 # 1500 kg/m3 is the mean of the generic reference value (1.4 - 1.6 g/cm3)
    Cp = 1.75,                  # kJ/(kg·K) generic reference value for polysaccharides: https://doi.org/10.1080/10942910701444705
    search_db = False
)

Phenolic_Compounds = bst.Chemical(
    ID = "Phenolic_Compounds", 
    MW = 536.9,                 # https://pubchem.ncbi.nlm.nih.gov/compound/lycopene
    phase = 's',
    rho = 1500,                 # https://www.chemspider.com/Chemical-Structure.388383.html
    Cp = 2.1,                   # Similar to cutin
    search_db = False
)

chemical_compounds = [
    "Water", "Ash", Lignin_Fiber, "Hemicellulose", "Cellulose", Lipids, 
    Protein, Carbohydrates, Phenolic_Compounds, "O2", "N2", "CO2", "SO2"
]
chemicals_manager = biob.ChemicalsManager(chemical_compounds)
chemicals_manager.set_thermodynamics()

# Results storage
results = []

# Loop over capacity
for Q in Q_values:

    print(f"\nRunning Q = {Q:.2f} kg/h")

    # Streams
    S1 = bst.Stream(
        ID = f"S1",         # Waste feed of olive pomace
        T = 298.15,         # K
        P = 101325,         # Pa (1 bar)
        units = "kg/hr",    
        Water = units_params["S-101"]["Water"] * Q,
        Ash = units_params["S-101"]["Ash"] * Q,
        Lignin_Fiber = units_params["S-101"]["Lignin"] * Q, 
        Hemicellulose = units_params["S-101"]["Hemicellulose"] * Q,
        Cellulose = units_params["S-101"]["Cellulose"] * Q,
        Lipids = units_params["S-101"]["Lipids"] * Q,
        Protein = units_params["S-101"]["Protein"] * Q,
        Carbohydrates = units_params["S-101"]["Carbohydrates"] * Q,
        Phenolic_Compounds = units_params["S-101"]["Phenols"] * Q,
    )

    S6 = bst.Stream(
        ID = f"S6",       # Input water flow in the boiler B-101
        T = 298.15,     # K
        P = 101325,     # Pa (1 bar)
        units = "kg/hr")
    
    S7 = bst.Stream(
        ID = f"S7",       # Input air flow in the boiler B-101
        T = 298.15,     # K
        P = 101325,     # Pa (1 bar)
        units = 'kg/hr')

    # Units
    S101 = SprayDryer(
        ID = f"S-101",
        ins = (S1,),
        outs = (f"2",f"3",), # Solids and water respectively
        moisture_content = units_params["S-101"]["Moisture_content"],
    )

    M101 = BallMill(
        ID = f"M-101",
        ins = (S101-0,),
        outs = (f"4",),
    ) 

    PM101 = PelletMill(
        ID = f"PM-101",
        ins = (M101-0,),
        outs = (f"5",)
    )

    B101 = BiomassCHP(
        ID = f"B-101",
        ins = (PM101-0, S6, S7,), # Biomass, water and air respectively
        outs = (f"8", f"9", f"10",), # Emissions, steam and ash
        boiler_efficiency = units_params["B-101"]["Boiler_efficiency"],
        heat_fraction = units_params["B-101"]["Heat_fraction"],
        electricity_fraction = units_params["B-101"]["Electricity_fraction"],
        LHV = units_params["B-101"]["LHV"],
        elemental_composition = units_params["B-101"]["Elemental_composition"],
        h_steam = units_params["B-101"]["h_steam"],
        h_water = units_params["B-101"]["h_water"]
    )

    # System
    chp_nac_system = bst.System(
        ID = f"CHP_nac",
        path = (
            S101,
            M101, 
            PM101, 
            B101),
        operating_hours = hrs,
    )

    # Process settings
    process_settings = biob.ProcessSettingsManager(
        CEPCI = tea_params["CEPCI"],
        electricity_price = prices["Electricity"],
        streams_price = {
            chp_nac_system.units[3].ins[1]: prices["Water"]
        }
    )
    process_settings.load_settings()
    
    # Simulate
    chp_nac_system.simulate()

    # CAPEX
    capex_results, _ = calculate_capex(
        chp_nac_system,
        process_type = "solid_fluids"
    )

    # OPEX
    opex_results, _ = opex(
        chp_nac_system,
        capex_results,
        prices,
        process_type = "solid_fluids",
    )

    # Energy balance
    electricity_produced = B101.elec_produced * hrs   # kWh/year
    heat_produced = B101.heat_produced * hrs         # kWh/year

    boiler_electricity_demand = sum(
        u.power_utility.consumption for u in chp_nac_system.units
    ) * hrs # kWh/year

    boiler_heat_demand = sum(
        hu.duty for u in chp_nac_system.units for hu in u.heat_utilities if hu.duty > 0
    ) / 3600 * hrs # kWh/year

    # Convert Q
    Q_year = Q * hrs # kg/year

    # Store
    results.append([
        Q_year,
        capex_results["Annual CAPEX"],
        opex_results["OPEX"],
        electricity_produced,
        heat_produced,
        boiler_electricity_demand,
        boiler_heat_demand,
    ])

# Dataframe
df = pd.DataFrame(results, columns=[
    "Q_kg_year",
    "CAPEX",
    "OPEX",
    "E_prod",
    "H_prod",
    "E_boiler",
    "H_boiler",
])

# Regression
def linear(Q, a, b):
    return a + b * Q

def proportional(Q, a):
    return a * Q

def power(Q, a, b):
    return a * Q **b

# Energy production
eta_e, _ = curve_fit(proportional, df["Q_kg_year"], df["E_prod"])
eta_h, _ = curve_fit(proportional, df["Q_kg_year"], df["H_prod"])

# Boiler
be_a, be_b = curve_fit(linear, df["Q_kg_year"], df["E_boiler"])[0]
bh_a, bh_b = curve_fit(linear, df["Q_kg_year"], df["H_boiler"])[0]

# CAPEX
capex_params, _ = curve_fit(power, df["Q_kg_year"], df["CAPEX"])
opex_params, _ = curve_fit(linear, df["Q_kg_year"], df["OPEX"])

a_capex, b_capex = capex_params
a_opex, b_opex = opex_params

# Export for MILP
params_export = {
    "eta_e": float(eta_e[0]),
    "eta_h": float(eta_h[0]),

    "boiler_E_a": float(be_a),
    "boiler_E_b": float(be_b),
    "boiler_H_a": float(bh_a),
    "boiler_H_b": float(bh_b),

    "oil_elec_factor": float(oil_elec_factor), 
    "oil_heat_factor": float(oil_heat_factor),

    "capex_a": float(a_capex),
    "capex_b": float(b_capex),
    "opex_a": float(a_opex),
    "opex_b": float(b_opex),
}

# Create figures
results_folder = PROJECT_ROOT / "results" / "chp" / "NAC" / "param_adjust"
results_folder.mkdir(parents=True, exist_ok=True)

Q_s = np.linspace(df["Q_kg_year"].min(), df["Q_kg_year"].max(), 200)

# ηe
plt.figure()
plt.scatter(df["Q_kg_year"], df["E_prod"])
plt.plot(Q_s, proportional(Q_s, *eta_e))
plt.title("Electricity efficiency")
plt.grid()
plt.savefig(os.path.join(results_folder, "chp_eta_e.png"), dpi=300)

# ηh
plt.figure()
plt.scatter(df["Q_kg_year"], df["H_prod"])
plt.plot(Q_s, proportional(Q_s, *eta_h))
plt.title("Heat efficiency")
plt.grid()
plt.savefig(os.path.join(results_folder, "chp_eta_h.png"), dpi=300)

# Boiler E
plt.figure()
plt.scatter(df["Q_kg_year"], df["E_boiler"])
plt.plot(Q_s, linear(Q_s, be_a, be_b))
plt.title("Boiler electricity demand")
plt.grid()
plt.savefig(os.path.join(results_folder, "chp_boiler_e.png"), dpi=300)

# Boiler H
plt.figure()
plt.scatter(df["Q_kg_year"], df["H_boiler"])
plt.plot(Q_s, linear(Q_s, bh_a, bh_b))
plt.title("Boiler heat demand")
plt.grid()
plt.savefig(os.path.join(results_folder, "chp_boiler_h.png"), dpi=300)

# CAPEX
plt.figure()
plt.scatter(df["Q_kg_year"], df["CAPEX"])
plt.plot(Q_s, power(Q_s, a_capex, b_capex))
plt.title("CAPEX")
plt.grid()
plt.savefig(os.path.join(results_folder, "chp_capex.png"), dpi=300)

# OPEX
plt.figure()
plt.scatter(df["Q_kg_year"], df["OPEX"])
plt.plot(Q_s, linear(Q_s, a_opex, b_opex))
plt.title("OPEX")
plt.grid()
plt.savefig(os.path.join(results_folder, "chp_opex.png"), dpi=300)

# Save
df.to_excel(results_folder / "chp_param_adjust.xlsx", index=False)

# Mass balance results
mass_balance = biob.ProcessMassBalance(chp_nac_system.streams)
streams_df = mass_balance.build_stream_table(excel_path=results_folder.parent / "chp_mass_balance.xlsx")

# Diagram
chp_nac_system.diagram(kind = 0, 
                   number = True, 
                   file=str(results_folder.parent / "chp_diagram"),
                   format = "svg")

# Export the parameters of the adjust
with (results_folder / "chp_economic_params.json").open("w", encoding="utf-8") as file:
    json.dump(params_export, file, indent=4)

print("Economic process parameters exported.")