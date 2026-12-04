"""
OPO process simulation and environmental surrogate model development.

This script simulates the extraction of olive pomace oil (OPO) from
two-phase olive pomace using BioSTEAM and BioBuilders. The process
includes biomass drying, milling, solvent extraction, solid-liquid
separation, solvent recovery, oil neutralization, and residual biomass
combustion for electricity and heat generation.

The process is evaluated across a range of biomass processing
capacities to estimate mass and energy balances, oil recovery,
resource consumption, waste generation, and direct atmospheric
emissions.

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

Oil production:
    Oil_prod = eta_oil * Q

Electricity demand:
    E_process = a_E + b_E * Q

Heat demand:
    H_process = a_H + b_H * Q

Biogenic CO2 uptake:
    CO2_uptake = f_uptake * Q

Water consumption:
    Water_consumed = f_water * Q

Hexane consumption:
    Hexane_consumed = f_hexane * Q

Sodium hydroxide consumption:
    NaOH_consumed = f_NaOH * Q

Ash generation:
    Ash_generated = f_ash * Q

Soapstock generation:
    Soap_generated = f_soap * Q

Residual solids generation:
    Solids_generated = f_solids * Q

Sulfur dioxide emissions:
    SO2_emitted = f_SO2 * Q

Carbon dioxide emissions:
    CO2_emitted = f_CO2 * Q

where Q is the annual biomass processing capacity (kg/year),
electricity and heat quantities are expressed in kWh/year,
oil production and inventory flows in kg/year.

Inputs
------
opo_data.json
    Biomass composition, extraction conditions, separation
    efficiencies, operating conditions, techno-economic
    assumptions, stream prices, and capacity range.

Outputs
-------
- Simulation results and fitted environmental surrogate models.
- Regression figures for electricity, heat, oil production,
  energy demand, resource consumption, waste generation,
  and atmospheric emissions.
- Process mass balance and flow diagram.
- JSON file containing environmental surrogate model
  coefficients for FLP.

Notes
-----
The surrogate models are calibrated within the specified
capacity range and should not be extrapolated without
further validation.

The LCI quantities represent process-level inventory flows.
Environmental impacts must be calculated separately using
appropriate life cycle impact assessment characterization factors.

The mass balance and process diagram correspond to the final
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
from unit_operations.biomass_CHP import BiomassCHP
from unit_operations.centrifuge import SolidsCentrifuge
from unit_operations.cstr import ContinuousStirredTankReactor
from unit_operations.extractor import ExtractionReactor
from unit_operations.flash import Flash
from unit_operations.rotary_vacuum_filter import RotaryVacuumFilter

np.set_printoptions(legacy=False)
from scipy.optimize import curve_fit
from warnings import filterwarnings ; filterwarnings('ignore')

# Load data
parameters = biob.parse_case_spec(PROJECT_ROOT / "data" / "opo_data.json")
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
olive_oil_elec_factor = 288000 / 1600 # kWh / ton olive oil
olive_oil_heat_factor = 336000 / 1600 # kWh / ton olive oil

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

Neutral_Oil = bst.Chemical(
    ID = "Neutral_Oil",           # Assumed as triolein
    MW = 885,                     # g/mol
    phase = 'l',
    rho = 913,                    # kg/m3
    Cp=2.25,                    # kJ/kg/K
    search_db = False
)

FFA = bst.Chemical(         # Assumed as oleic acid (dominant in pomace oil)
    ID = "FFA",
    MW = 282.47,                  # g/mol
    phase = 'l',
    rho = 895,                    # kg/m3
    Cp = 2.0,                     # kJ/kg/K   
    search_db = False       
)

Soapstock = bst.Chemical(
    ID = "Soapstock",           # Modeled as sodium oleate
    MW = 304.44,                  # g/mol
    phase = 's',
    rho = 900,                    # kg/m3
    Cp = 1.8,                     # kJ/kg/K
    search_db = False
) 

chemical_compounds = [
    "Water", "Ash", Lignin_Fiber, "Hemicellulose", "Cellulose", Lipids, Protein, Carbohydrates, Phenolic_Compounds, 
    "Hexane", Neutral_Oil, FFA, Soapstock, "N2", "O2", "CO2", "CH4", "SO2", "SodiumHydroxide",
]
chemicals_manager = biob.ChemicalsManager(chemical_compounds)
chemicals_manager.set_thermodynamics()

# Results storage
results = []

# Loop over capacity
for Q in Q_values:

    print(f"\nRunning Q = {Q:.2f} kg/hr")

    # Streams
    S1 = bst.Stream(
        ID = f"S1",      # Waste feed of olive pomace
        T = 298.15,              # K
        P = 101325,              # Pa (1 bar)
        units = "kg/hr",
        Water = units_params["S-101"]["Water"] * Q,
        Ash = units_params["S-101"]["Ash"] * Q,
        Lignin_Fiber = units_params["S-101"]["Lignin"] * Q,
        Hemicellulose = units_params["S-101"]["Hemicellulose"] * Q,
        Cellulose = units_params["S-101"]["Cellulose"] * Q,
        Lipids = units_params["S-101"]["Lipids"] * Q,
        Protein = units_params["S-101"]["Protein"] * Q,
        Carbohydrates = units_params["S-101"]["Carbohydrates"] * Q,
        Phenolic_Compounds = units_params["S-101"]["Phenols"] * Q
    )

    S5 = bst.Stream(
        ID = f"S5",      
        T = 298.15,             # K
        P = 101325,             # Pa (1 bar)
        units = "kg/hr",
    )

    S11 = bst.Stream(
        ID = f"S11",      
        T = 298.15,             # K
        P = 101325,             # Pa (1 bar)
        units = "kg/hr",
    )

    S12 = bst.Stream(
        ID = f"S12",
        T = 298.15,             # K
        P = 101325,             # Pa (1 bar)
        units = "kg/hr"
    )

    S13 = bst.Stream(
        ID = f"S13",
        T = 298.15,             # K
        P = 101325,             # Pa (1 bar)
        units = "kg/hr"
    )

    S17 = bst.Stream(
        ID = f"S17",
        T = 298.15,             # K
        P = 101325,             # Pa (1 bar)
        units = "kg/hr"
    )

    # Units
    S101 = SprayDryer(
    ID = f"S-101",
    ins = (S1,),
    outs = (f"2", f"3"),
    moisture_content = units_params["S-101"]["Moisture_content"],
)

    M101 = BallMill(
        ID = f"M-101",
        ins = (S101-0,),
        outs = (f"4",),
    )

    R101 = ExtractionReactor(
        ID = f"R-101",
        ins = (M101-0, S11,),
        outs = (f"6",),
        extract_reaction = bst.ParallelReaction([
            bst.Reaction(
                'Lipids -> Neutral_Oil',
                reactant = 'Lipids',
                X = units_params["R-101"]["Yield"] * units_params["R-101"]["Neutral_Oil_Composition"],
                basis = 'wt'
            ),

            bst.Reaction(
                'Lipids -> FFA',
                reactant = 'Lipids',
                X = units_params["R-101"]["Yield"] * units_params["R-101"]["FFA_Composition"], 
                basis = 'wt'
            )
        ]),
        tau = units_params["R-101"]["Tau"],
        operating_T = units_params["R-101"]["T"],
        operating_P = units_params["R-101"]["P"],
        kW_per_m3 = 0.75
    )

    F101 = RotaryVacuumFilter(
        ID = f"F-101",
        ins = (R101-0,),
        outs = (f"7", f"8",),
        split = units_params["F-101"]["Split"],
        moisture_content = units_params["F-101"]["Moisture"]
    )

    V101 = Flash(
        ID = f"V-101",
        ins = (F101-1,),
        outs = (f"9", f"10",),
        P = units_params["V-101"]["P"],
        T = units_params["V-101"]["T"],
        has_vapor_condenser = True
    )

    TK101 = bst.Mixer(
        ID = f"TK-101",
        ins = (V101-0, S5),
        outs = (S11,)
    )

    @TK101.add_specification(run = True)
    def makeup_hexane():
        """
        """
        recycle = TK101.ins[0]
        fresh = TK101.ins[1]

        target = (
            units_params["R-101"]["Solvent_Ratio"]
            * M101.outs[0].F_mass
        )

        fresh.imass["Hexane"] = max(
            0,
            target - recycle.imass["Hexane"]
        )

    B301 = BiomassCHP(
        ID = f"B-301",
        ins = (F101-0, S12, S13,),      # Biomass, water and air respectively
        outs = (f"14", f"15", f"16",),     # Emissions, steam and ash respectively
        boiler_efficiency = units_params["B-301"]["Boiler_efficiency"],
        heat_fraction = units_params["B-301"]["Heat_fraction"],
        electricity_fraction = units_params["B-301"]["Electricity_fraction"],
        LHV = units_params["B-301"]["LHV"],
        elemental_composition = units_params["B-301"]["Elemental_composition"],
        h_steam = units_params["B-301"]["h_steam"],
        h_water = units_params["B-301"]["h_water"]
    )

    R201 = ContinuousStirredTankReactor(
        ID = f"R-201",
        ins = (V101-1, S17,),
        outs = (f"18",),
        reaction = bst.Reaction(
            'FFA + SodiumHydroxide -> Soapstock + Water',
            reactant = 'FFA',
            X = 0.98,
            basis = 'mol'
        ),
        tau = units_params["R-201"]["Tau"],
        operating_T = units_params["R-201"]["T"],
        operating_P = units_params["R-201"]["P"],
        kW_per_m3 = 0.75
    )

    @R201.add_specification(run = True)
    def add_NaOH():
        FFA_mol = R201.ins[0].imol['FFA']
        S17.imol['SodiumHydroxide'] = FFA_mol

    C201 = SolidsCentrifuge(
        ID = f"C-201",
        ins = (R201-0,),
        outs = (f"19", f"20",),
        split = units_params["C-201"]["Split"],
        moisture_content = units_params["C-201"]["Moisture"],
    )

    F201 = RotaryVacuumFilter(
        ID = f"F-201",
        ins = (C201-1, ),
        outs = (f"21", f"22",),
        split = units_params["F-201"]["Split"],
        moisture_content = units_params["F-201"]["Moisture"]
    )

    opo_cf_system = bst.System(
        ID = f"OPO_cf",
        path = [
            S101,
            M101,
            TK101,
            R101,
            F101,
            V101,
            B301,
            R201,
            C201,
            F201
        ],
        recycle = (S11,),
        operating_hours = hrs
    )

    # Process settings
    process_settings = biob.ProcessSettingsManager(
        CEPCI = tea_params["CEPCI"],
        electricity_price = prices["Electricity"],
        streams_price ={
            opo_cf_system.units[2].ins[1]: prices["Hexane"],
            opo_cf_system.units[6].ins[1]: prices["Water"],
            opo_cf_system.units[7].ins[1]: prices["SodiumHydroxide"]
        }
    )
    process_settings.load_settings()

    # Simulate
    opo_cf_system.simulate()

    # Energy balance
    electricity_produced = B301.elec_produced * hrs   # kWh/year
    heat_produced = B301.heat_produced * hrs         # kWh/year

    process_electricity_demand = sum(
        u.power_utility.consumption for u in opo_cf_system.units
    ) * hrs # kWh/year

    process_heat_demand = sum(
        hu.duty for u in opo_cf_system.units for hu in u.heat_utilities if hu.duty > 0
    ) / 3600 * hrs # kWh/year

    # Convert Q
    Q_year = Q * hrs # kg/year

    # Oil pomace production
    oil_produced = F201.outs[1].F_mass * hrs # kg/year

    # Carbon tracking: Uptake
    biomass_in = S101.ins[0]
    C_in = (biomass_in.imass["Lignin_Fiber"] + biomass_in.imass["Hemicellulose"] + biomass_in.imass["Cellulose"] + biomass_in.imass["Lipids"] + biomass_in.imass["Protein"] + biomass_in.imass["Carbohydrates"] + biomass_in.imass["Phenolic_Compounds"]) * 0.495
    CO2_in = C_in *(44/12) # kg/hr

    # LCI
    CO2_uptake = CO2_in * hrs # kg/year
    water_consumed = B301.ins[1].F_mass * hrs # kg/year
    hexane_consumed = TK101.ins[1].F_mass * hrs # kg/year
    naoh_consumed = R201.ins[1].F_mass * hrs # kg/year
    
    ash_generated = B301.outs[2].F_mass * hrs # kg/year
    soap_generated = C201.outs[0].F_mass * hrs # kg/year
    solids_generated = F201.outs[0].F_mass * hrs # kg/year

    SO2_emitted = B301.outs[0].imass["SO2"] * hrs # kg/year
    CO2_emitted = B301.outs[0].imass["CO2"] * hrs # kg/year

    # Store
    results.append([
        Q_year,
        electricity_produced,
        heat_produced,
        process_electricity_demand,
        process_heat_demand,
        oil_produced,
        CO2_uptake,
        water_consumed,
        hexane_consumed,
        naoh_consumed,
        ash_generated,
        soap_generated,
        solids_generated,
        SO2_emitted,
        CO2_emitted
    ])
    
# Dataframe
df = pd.DataFrame(results, columns=[
    "Q_kg_year",
    "E_prod",
    "H_prod",
    "E_process",
    "H_process",
    "Oil_kg_year",
    "CO2_uptake",
    "Water_consumed",
    "Hexane_consumed",
    "NaOH_consumed",
    "Ash_generated",
    "Soap_generated",
    "Solids_generated",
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

# Energy and oil production
eta_e, _ = curve_fit(proportional, df["Q_kg_year"], df["E_prod"])
eta_h, _ = curve_fit(proportional, df["Q_kg_year"], df["H_prod"])
eta_oil,_ = curve_fit(proportional, df["Q_kg_year"], df["Oil_kg_year"])

# Energy demand (process)
pe_a, pe_b = curve_fit(linear, df["Q_kg_year"], df["E_process"])[0]
ph_a, ph_b = curve_fit(linear, df["Q_kg_year"], df["H_process"])[0]

# LCI
co2_uptake_perkg, _ =  curve_fit(proportional, df["Q_kg_year"], df["CO2_uptake"])
water_perkg, _ = curve_fit(proportional, df["Q_kg_year"], df["Water_consumed"])
hexane_perkg, _ = curve_fit(proportional, df["Q_kg_year"], df["Hexane_consumed"])
naoh_perkg, _ = curve_fit(proportional, df["Q_kg_year"], df["NaOH_consumed"])
ash_perkg, _ = curve_fit(proportional, df["Q_kg_year"], df["Ash_generated"])
soap_perkg, _ = curve_fit(proportional, df["Q_kg_year"], df["Soap_generated"])
solids_perkg, _ = curve_fit(proportional, df["Q_kg_year"], df["Solids_generated"])
so2_emitted_perkg, _ = curve_fit(proportional, df["Q_kg_year"], df["SO2_emitted"])
co2_emitted_perkg, _ = curve_fit(proportional, df["Q_kg_year"], df["CO2_emitted"])

# Export for MILP
params_export = {
    "eta_e": float(eta_e[0]),
    "eta_h": float(eta_h[0]),
    "eta_oil": float(eta_oil[0]),

    "process_E_a": float(pe_a),
    "process_E_b": float(pe_b),
    "process_H_a": float(ph_a),
    "process_H_b": float(ph_b),

    "olive_oil_elec_factor": float(olive_oil_elec_factor), 
    "olive_oil_heat_factor": float(olive_oil_heat_factor),

    "co2_uptake_perkg": float(co2_uptake_perkg[0]),
    "water_perkg": float(water_perkg[0]),
    "hexane_perkg": float(hexane_perkg[0]),
    "naoh_perkg": float(naoh_perkg[0]),
    "ash_perkg": float(ash_perkg[0]),
    "soap_perkg": float(soap_perkg[0]),
    "solids_perkg": float(solids_perkg[0]),
    "so2_perkg": float(so2_emitted_perkg[0]),
    "co2_perkg": float(co2_emitted_perkg[0])
}

# Create figures
results_folder = PROJECT_ROOT / "results" / "opo" / "CF" / "param_adjust"
os.makedirs(results_folder, exist_ok=True)

Q_s = np.linspace(df["Q_kg_year"].min(), df["Q_kg_year"].max(), 200)

# ηe
plt.figure()
plt.scatter(df["Q_kg_year"], df["E_prod"])
plt.plot(Q_s, proportional(Q_s, *eta_e))
plt.title("Electricity efficiency")
plt.grid()
plt.savefig(os.path.join(results_folder, "opo_eta_e.png"), dpi=300)

# ηh
plt.figure()
plt.scatter(df["Q_kg_year"], df["H_prod"])
plt.plot(Q_s, proportional(Q_s, *eta_h))
plt.title("Heat efficiency")
plt.grid()
plt.savefig(os.path.join(results_folder, "opo_eta_h.png"), dpi=300)

# ηoil
plt.figure()
plt.scatter(df["Q_kg_year"], df["Oil_kg_year"])
plt.plot(Q_s, proportional(Q_s, *eta_oil))
plt.title("Oil efficiency")
plt.grid()
plt.savefig(os.path.join(results_folder, "opo_eta_oil.png"), dpi=300)

# Process E
plt.figure()
plt.scatter(df["Q_kg_year"], df["E_process"])
plt.plot(Q_s, linear(Q_s, pe_a, pe_b))
plt.title("Process electricity demand")
plt.grid()
plt.savefig(os.path.join(results_folder, "opo_process_e.png"), dpi=300)

# Process H
plt.figure()
plt.scatter(df["Q_kg_year"], df["H_process"])
plt.plot(Q_s, linear(Q_s, ph_a, ph_b))
plt.title("Process heat demand")
plt.grid()
plt.savefig(os.path.join(results_folder, "opo_process_h.png"), dpi=300)

# CO2 uptake
plt.figure()
plt.scatter(df["Q_kg_year"], df["CO2_uptake"])
plt.plot(Q_s, proportional(Q_s, *co2_uptake_perkg))
plt.title("CO2 uptake")
plt.grid()
plt.savefig(os.path.join(results_folder, "opo_co2_uptake.png"), dpi=300)

# Water consumed
plt.figure()
plt.scatter(df["Q_kg_year"], df["Water_consumed"])
plt.plot(Q_s, proportional(Q_s, *water_perkg))
plt.title("Water consumed")
plt.grid()
plt.savefig(os.path.join(results_folder, "opo_water.png"), dpi=300)

# Hexane consumed
plt.figure()
plt.scatter(df["Q_kg_year"], df["Hexane_consumed"])
plt.plot(Q_s, proportional(Q_s, *hexane_perkg))
plt.title("Hexane consumed")
plt.grid()
plt.savefig(os.path.join(results_folder, "opo_hexane.png"), dpi=300)

# NaOH consumed
plt.figure()
plt.scatter(df["Q_kg_year"], df["NaOH_consumed"])
plt.plot(Q_s, proportional(Q_s, *naoh_perkg))
plt.title("NaOH consumed")
plt.grid()
plt.savefig(os.path.join(results_folder, "opo_naoh.png"), dpi=300)

# Ash generated
plt.figure()
plt.scatter(df["Q_kg_year"], df["Ash_generated"])
plt.plot(Q_s, proportional(Q_s, *ash_perkg))
plt.title("Ash generated")
plt.grid()
plt.savefig(os.path.join(results_folder, "opo_ash.png"), dpi=300)

# Soap generated
plt.figure()
plt.scatter(df["Q_kg_year"], df["Soap_generated"])
plt.plot(Q_s, proportional(Q_s, *soap_perkg))
plt.title("Soap generated")
plt.grid()
plt.savefig(os.path.join(results_folder, "opo_soap.png"), dpi=300)

# Solids generated
plt.figure()
plt.scatter(df["Q_kg_year"], df["Solids_generated"])
plt.plot(Q_s, proportional(Q_s, *solids_perkg))
plt.title("Solids generated")
plt.grid()
plt.savefig(os.path.join(results_folder, "opo_solids.png"), dpi=300)

# SO2 emitted
plt.figure()
plt.scatter(df["Q_kg_year"], df["SO2_emitted"])
plt.plot(Q_s, proportional(Q_s, *so2_emitted_perkg))
plt.title("SO2 emitted")
plt.grid()
plt.savefig(os.path.join(results_folder, "opo_so2_emitted.png"), dpi=300)

# CO2 emitted
plt.figure()
plt.scatter(df["Q_kg_year"], df["CO2_emitted"])
plt.plot(Q_s, proportional(Q_s, *co2_emitted_perkg))
plt.title("CO2 emitted")
plt.grid()
plt.savefig(os.path.join(results_folder, "opo_co2_emitted.png"), dpi=300)

# Save
df.to_excel(results_folder / "opo_param_adjust.xlsx", index=False)

# Mass balance results
mass_balance = biob.ProcessMassBalance(opo_cf_system.streams)
streams_df = mass_balance.build_stream_table(excel_path=results_folder.parent / "opo_mass_balance.xlsx")

# Diagram
opo_cf_system.diagram(kind = 0, 
                   number = True, 
                   file=str(results_folder.parent / "opo_diagram"), 
                   format = "svg")

# Export the parameters of the adjust
with (results_folder / "opo_environmental_params.json").open("w", encoding="utf-8") as file:
    json.dump(params_export, file, indent=4)

print("Environmental process parameters exported.")