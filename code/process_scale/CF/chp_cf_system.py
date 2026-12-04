"""
CHP process simulation and surrogate model development.

This script simulates the combined heat and power (CHP) valorization
of two-phase olive pomace using BioSTEAM and BioBuilders. The process
includes biomass drying, milling, pelletization, and combustion for
electricity and heat generation.

The process is evaluated across a range of biomass processing
capacities to estimate mass and energy balances, resource consumption,
and direct atmospheric emissions.

Regression models are fitted to the simulation results to represent
process performance and life cycle inventory (LCI) flows as functions
of biomass processing capacity.

The resulting surrogate models are used as inputs to the
environmental facility location and supply chain optimization
model (FLP).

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

Biogenic CO2 uptake:
    CO2_uptake = f_uptake * Q

Water consumption:
    Water_consumed = f_water * Q

Ash generation:
    Ash_generated = f_ash * Q

Sulfur dioxide emissions:
    SO2_emitted = f_SO2 * Q

Carbon dioxide emissions:
    CO2_emitted = f_CO2 * Q

where Q is the annual biomass processing capacity (kg/year),
energy quantities are expressed in kWh/year, and inventory
flows in kg/year.

Inputs
------
chp_data.json
    Biomass composition, process operating parameters,
    techno-economic assumptions, stream prices, and
    processing capacity range.

Outputs
-------
- Simulation results and fitted environmental surrogate models.
- Regression figures for energy production, energy demand,
  resource consumption, and atmospheric emissions.
- Process mass balance and flow diagram.
- Carbon tracking table.
- JSON file containing environmental surrogate model
  coefficients for the FLP.

Notes
-----
The surrogate models are calibrated within the specified
capacity range and should not be extrapolated without
further validation.

The LCI quantities calculated here represent process-level
inventory flows. Environmental impacts must be calculated
separately using appropriate characterization factors.

The mass balance, process diagram, correspond to the final 
capacity evaluated in the simulation loop.
"""

import numpy as np
import pandas as pd
import scipy.stats
import numba
numba.types.bool = numba.types.bool_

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

np.set_printoptions(legacy=False)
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
        ID = f"S1",           # Waste feed of olive pomace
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
    chp_cf_system = bst.System(
        ID = f"CHP_cf",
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
            chp_cf_system.units[3].ins[1]: prices["Water"]
        }
    )
    process_settings.load_settings()
    
    # Simulate
    chp_cf_system.simulate()

    # Carbon tracking: Uptake
    biomass_in = S101.ins[0]
    C_in = (biomass_in.imass["Lignin_Fiber"] + biomass_in.imass["Hemicellulose"] + biomass_in.imass["Cellulose"] + biomass_in.imass["Lipids"] + biomass_in.imass["Protein"] + biomass_in.imass["Carbohydrates"] + biomass_in.imass["Phenolic_Compounds"]) * 0.495
    CO2_in = C_in *(44/12) # kg/hr

    # Carbon tracking: Emission
    CO2_out = B101.outs[0].imass["CO2"] # kg/hr
    C_out = CO2_out * (12/44)

    # LCI
    CO2_uptake = CO2_in * hrs # kg/year
    water_consumed = B101.ins[1].F_mass * hrs # kg/year
    ash_generated = B101.outs[2].F_mass * hrs # kg/year
    SO2_emitted = B101.outs[0].imass["SO2"] * hrs # kg/year
    CO2_emitted = CO2_out * hrs # kg/year

    # Energy balance
    electricity_produced = B101.elec_produced * hrs   # kWh/year
    heat_produced = B101.heat_produced * hrs         # kWh/year

    boiler_electricity_demand = sum(
        u.power_utility.consumption for u in chp_cf_system.units
    ) * hrs # kWh/year

    boiler_heat_demand = sum(
        hu.duty for u in chp_cf_system.units for hu in u.heat_utilities if hu.duty > 0
    ) / 3600 * hrs # kWh/year

    # Convert Q
    Q_year = Q * hrs # kg/year

    # Store
    results.append([
        Q_year,
        electricity_produced,
        heat_produced,
        boiler_electricity_demand,
        boiler_heat_demand,
        CO2_in,
        CO2_out,
        CO2_uptake,
        water_consumed,
        ash_generated,
        SO2_emitted,
        CO2_emitted
    ])

# Dataframe
df = pd.DataFrame(results, columns=[
    "Q_kg_year",
    "E_prod",
    "H_prod",
    "E_boiler",
    "H_boiler",
    "CO2_in",
    "CO2_out",
    "CO2_uptake",
    "Water_consumed",
    "Ash_generated",
    "SO2_emitted",
    "CO2_emitted"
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

# LCI
co2_uptake_perkg, _ = curve_fit(proportional, df["Q_kg_year"], df["CO2_uptake"])
water_perkg, _ = curve_fit(proportional, df["Q_kg_year"], df["Water_consumed"])
ash_perkg, _ = curve_fit(proportional, df["Q_kg_year"], df["Ash_generated"])
so2_emitted_perkg, _ = curve_fit(proportional, df["Q_kg_year"], df["SO2_emitted"])
co2_emitted_perkg, _ = curve_fit(proportional, df["Q_kg_year"], df["CO2_emitted"])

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

    "co2_uptake_perkg": float(co2_uptake_perkg[0]),
    "water_perkg": float(water_perkg[0]),
    "ash_perkg": float(ash_perkg[0]),
    "so2_perkg": float(so2_emitted_perkg[0]),
    "co2_perkg": float(co2_emitted_perkg[0])
}

# Create figures
results_folder = PROJECT_ROOT / "results" / "chp" / "CF" / "param_adjust"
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

# CO2 uptake
plt.figure()
plt.scatter(df["Q_kg_year"], df["CO2_uptake"])
plt.plot(Q_s, proportional(Q_s, *co2_uptake_perkg))
plt.title("CO2 uptake")
plt.grid()
plt.savefig(os.path.join(results_folder, "chp_co2_uptake.png"), dpi=300)

# Water consumed
plt.figure()
plt.scatter(df["Q_kg_year"], df["Water_consumed"])
plt.plot(Q_s, proportional(Q_s, *water_perkg))
plt.title("Water consumed")
plt.grid()
plt.savefig(os.path.join(results_folder, "chp_water.png"), dpi=300)

# Ash generated
plt.figure()
plt.scatter(df["Q_kg_year"], df["Ash_generated"])
plt.plot(Q_s, proportional(Q_s, *ash_perkg))
plt.title("Ash generated")
plt.grid()
plt.savefig(os.path.join(results_folder, "chp_ash.png"), dpi=300)

# SO2 emitted
plt.figure()
plt.scatter(df["Q_kg_year"], df["SO2_emitted"])
plt.plot(Q_s, proportional(Q_s, *so2_emitted_perkg))
plt.title("SO2 emitted")
plt.grid()
plt.savefig(os.path.join(results_folder, "chp_so2_emitted.png"), dpi=300)

# CO2 emitted
plt.figure()
plt.scatter(df["Q_kg_year"], df["CO2_emitted"])
plt.plot(Q_s, proportional(Q_s, *co2_emitted_perkg))
plt.title("CO2 emitted")
plt.grid()
plt.savefig(os.path.join(results_folder, "chp_co2_emitted.png"), dpi=300)

# Save
df.to_excel(results_folder / "chp_param_adjust.xlsx", index=False)

# Mass balance results
mass_balance = biob.ProcessMassBalance(chp_cf_system.streams)
streams_df = mass_balance.build_stream_table(excel_path=results_folder.parent / "chp_mass_balance.xlsx")

# Diagram
chp_cf_system.diagram(kind = 0, 
                   number = True, 
                   file=str(results_folder.parent / "chp_diagram"),
                   format = "svg")

# Export the parameters of the adjust
with (results_folder / "chp_environmental_params.json").open("w", encoding="utf-8") as file:
    json.dump(params_export, file, indent=4)

print("Environmental process parameters exported.")