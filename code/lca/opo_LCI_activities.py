"""
Identification and export of life cycle inventory activities for OPO.

This script searches the ecoinvent consequential database using
Brightway to identify life cycle inventory (LCI) activities and
elementary flows relevant to the environmental assessment of
two-phase olive pomace valorization through oil extraction and
combined heat and power (OPO).

The script retrieves potential background datasets for electricity,
heat, hexane, sodium hydroxide, water, waste treatment, wastewater
treatment, and transportation, together with selected elementary
emissions from the biosphere database.

The identified activities and flows are exported to an Excel
workbook to support the selection and documentation of background
inventory datasets for subsequent life cycle assessment (LCA).

Database configuration
----------------------
Brightway project
    FLP_TOP_Case_study

Technosphere database
    ecoinvent-3.8-consequential

Biosphere database
    ecoinvent-3.8-biosphere

Activity selection
------------------
Electricity
    Activities containing "market for electricity".

Heat
    Activities containing "market for heat".

Hexane
    Activities containing "market for hexane".

Sodium hydroxide
    Activities containing "market for sodium hydroxide".

Water
    Activities containing "tap water".

Landfill
    Activities containing "landfill".

Wastewater
    Activities containing "treatment of wastewater".

Road transportation
    Activities containing "transport" and at least one of
    the terms "lorry", "truck", or "road".

Pipeline transportation
    Activities containing "pipeline".

Elementary flow selection
-------------------------
Carbon dioxide
    Biosphere flows containing "carbon dioxide".

Sulfur dioxide
    Biosphere flows containing "sulfur dioxide".

Inputs
------
Brightway project
    Existing Brightway project containing the required
    ecoinvent technosphere and biosphere databases.

ecoinvent database
    Background life cycle inventory activities, including
    their names, geographical locations, units, and identifiers.

Biosphere database
    Elementary flows, including their names, environmental
    compartments, units, and identifiers.

Outputs
-------
opo_lci_consequential.xlsx
    Excel workbook containing ten worksheets:

    Electricity
        Candidate electricity supply activities.

    Heat
        Candidate heat supply activities.

    Hexane
        Candidate hexane supply activities.

    NaOH
        Candidate sodium hydroxide supply activities.

    Water
        Candidate water supply activities.

    CO2_flows
        Carbon dioxide elementary flows.

    SO2_flows
        Sulfur dioxide elementary flows.

    Landfill
        Candidate landfill and waste treatment activities.

    Wastewater
        Candidate wastewater treatment activities.

    Transport
        Candidate road and pipeline transportation activities.

Notes
-----
This script identifies candidate background inventory datasets.
It does not calculate life cycle inventory totals or environmental
impacts.
"""

import bw2data as bd
import pandas as pd
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Output directory
output_path = PROJECT_ROOT / "results" / "opo" / "CF"
output_path.mkdir(parents=True, exist_ok=True)

# Brightway project
bd.projects.set_current("FLP_TOP_Case_study")

print("Current project:", bd.projects.current)
print("Databases:", list(bd.databases))

# Load databases
ecoinvent_db = "ecoinvent-3.8-consequential"
biosphere_db = "ecoinvent-3.8-biosphere"

if ecoinvent_db not in bd.databases:
    raise RuntimeError(f"Database '{ecoinvent_db}' does not exist.")
if biosphere_db not in bd.databases:
    raise RuntimeError(f"Database '{biosphere_db}' does not exist.")

ecoinvent = bd.Database(ecoinvent_db)
biosphere = bd.Database(biosphere_db)

if len(ecoinvent) == 0:
    raise RuntimeError("Ecoinvent is empty or not correctly imported.")
if len(biosphere) == 0:
    raise RuntimeError("Biosphere database is empty or not correctly imported.")

print("Number of activities in ecoinvent:", len(ecoinvent))
print("Number of flows in biosphere:", len(biosphere))

# Empty tables
electricity_options = []
heat_options = []
hexane_options = []
naoh_options = []
water_options = []

co2_options = []
so2_options = []

landfill_options = []
wastewater_options = []

transport_options = []

# Search ecoinvent activities
for act in ecoinvent:
    name = act.get("name", "")
    name_lower = name.lower()

    # Electricity
    if "market for electricity" in name_lower:
        electricity_options.append({
            "Name": name,
            "Location": act.get("location", ""),
            "Unit": act.get("unit", ""),
            "Database": act.get("database", ""),
            "Code": act.get("code", "")
        })

    # Heat
    if "market for heat" in name_lower:
        heat_options.append({
            "Name": name,
            "Location": act.get("location", ""),
            "Unit": act.get("unit", ""),
            "Database": act.get("database", ""),
            "Code": act.get("code", "")
        })

    # Hexane
    if "market for hexane" in name.lower():
        hexane_options.append({
            "Name": name,
            "Location": act.get("location", ""),
            "Unit": act.get("unit", ""),
            "Database": act.get("database", ""),
            "Code": act.get("code", "")
        })

    # Sodium hydroxide
    if "market for sodium hydroxide" in name.lower():
        naoh_options.append({
            "Name": name,
            "Location": act.get("location", ""),
            "Unit": act.get("unit", ""),
            "Database": act.get("database", ""),
            "Code": act.get("code", "")
        })

    # Water
    if "tap water" in name_lower:
        water_options.append({
            "Name": name,
            "Location": act.get("location", ""),
            "Unit": act.get("unit", ""),
            "Database": act.get("database", ""),
            "Code": act.get("code", "")
        })

    # Landfill and waste treatment
    if "landfill" in name_lower:
        landfill_options.append({
            "Name": name,
            "Location": act.get("location", ""),
            "Unit": act.get("unit", ""),
            "Database": act.get("database", ""),
            "Code": act.get("code", "")
        })

    if "treatment of wastewater" in name:
        wastewater_options.append({
            "Name": name,
            "Location": act.get("location", ""),
            "Unit": act.get("unit", ""),
            "Database": act.get("database", ""),
            "Code": act.get("code", "")
        })

    # Road transportation
    if (
        "transport" in name_lower
        and (
            "lorry" in name_lower
            or "truck" in name_lower
            or "road" in name_lower
        )
    ):
        transport_options.append({
            "Name": name,
            "Location": act.get("location", ""),
            "Unit": act.get("unit", ""),
            "Database": act.get("database", ""),
            "Code": act.get("code", ""),
            "Type": "Road"
        })

    # Pipeline
    if "pipeline" in name_lower:
        transport_options.append({
            "Name": name,
            "Location": act.get("location", ""),
            "Unit": act.get("unit", ""),
            "Database": act.get("database", ""),
            "Code": act.get("code", ""),
            "Type": "Pipeline"
        })

# Search biosphere flows
for flow in biosphere:
    name = flow.get("name", "")
    name_lower = name.lower()

    # CO2 flows
    if "carbon dioxide" in name_lower:
        co2_options.append({
            "Name": name,
            "Categories": "; ".join(
                flow.get("categories", [])
            ),
            "Unit": flow.get("unit", ""),
            "Database": flow.get("database", ""),
            "Code": flow.get("code", "")
        })

    # SO2 flows
    if "sulfur dioxide" in name_lower:
        so2_options.append({
            "Name": name,
            "Categories": "; ".join(
                flow.get("categories", [])
            ),
            "Unit": flow.get("unit", ""),
            "Database": flow.get("database", ""),
            "Code": flow.get("code", "")
        })

# Convert lists to DataFrames
df_electricity = pd.DataFrame(electricity_options)
df_heat = pd.DataFrame(heat_options)
df_hexane = pd.DataFrame(hexane_options)
df_naoh = pd.DataFrame(naoh_options)
df_water = pd.DataFrame(water_options)

df_co2 = pd.DataFrame(co2_options)
df_so2 = pd.DataFrame(so2_options)

df_landfill = pd.DataFrame(landfill_options)
df_wastewater = pd.DataFrame(landfill_options)

df_transport = pd.DataFrame(transport_options)

# Output Excel file
file_path = output_path / "opo_lci_consequential.xlsx"

# Export to Excel
with pd.ExcelWriter(file_path, engine="openpyxl") as writer:
    df_electricity.to_excel(writer, sheet_name="Electricity", index=False)
    df_heat.to_excel(writer, sheet_name="Heat", index=False)
    df_hexane.to_excel(writer, sheet_name="Hexane", index=False)
    df_naoh.to_excel(writer, sheet_name="NaOH", index=False)
    df_water.to_excel(writer, sheet_name="Water", index=False)
    df_co2.to_excel(writer, sheet_name="CO2_flows", index=False)
    df_so2.to_excel(writer, sheet_name="SO2_flows", index=False)
    df_landfill.to_excel(writer, sheet_name="Landfill", index=False)
    df_wastewater.to_excel(writer, sheet_name="Wastewater", index=False)
    df_transport.to_excel(writer, sheet_name="Transport", index=False)