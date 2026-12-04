"""
Configuration and comparison characterization methods.

This script creates and documents two alternative global warming
potential (GWP100) characterization methods in Brightway for the
environmental assessment of two-phase olive pomace valorization.

The first method corresponds to the original ecoinvent IPCC 2013
climate change characterization method, in which biogenic carbon
dioxide uptake and emissions are characterized according to the
original characterization factors.

The second method is derived from the original method by setting
the characterization factors of two specified biogenic carbon
dioxide flows to zero.

Database configuration
----------------------
Brightway project
    FLP_TOP_Case_study

Technosphere database
    ecoinvent-3.8-consequential

Biosphere database
    ecoinvent-3.8-biosphere

Inputs
------
Brightway project
    Existing Brightway project containing the original
    IPCC 2013 GWP100 characterization method.

Original characterization factors
    Characterization factors associated with the original
    IPCC 2013 climate change method.

Biosphere elementary flows
    Flow names, environmental compartments, units, and
    identifiers used to identify the biogenic CO2 exchanges.

Outputs
-------
IPCC2013_GWP100_factors.xlsx
    Excel workbook containing three worksheets:

    LCA_methods
        List of characterization methods registered in the
        active Brightway project.

    -1+1
        Original IPCC 2013 GWP100 characterization factors.

    0-0
        Alternative characterization factors with the
        specified biogenic CO2 flows set to zero.

Notes
-----
The script does not calculate environmental impacts.
Subsequent LCA calculations must explicitly select the
appropriate characterization method.

Re-running the script replaces the previously registered
alternative method while preserving the original method.
"""

import bw2data as bd
import pandas as pd
from pathlib import Path

# Output path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
output_path = PROJECT_ROOT / "results"
output_path.mkdir(parents=True, exist_ok=True)

# Brightway project
bd.projects.set_current("FLP_TOP_Case_study")
print("Databases:", list(bd.databases))

# Load databases
ecoinvent = bd.Database("ecoinvent-3.8-consequential")
biosphere = bd.Database("ecoinvent-3.8-biosphere")

if len(ecoinvent) == 0:
    raise RuntimeError("Ecoinvent is not correctly imported")
print("Number of activities in ecoinvent:", len(ecoinvent))

# Original IPCC 2013 method
method_11 = (
    "IPCC 2013",
    "climate change",
    "GWP 100a"
)

# Uptake = 0, emission = 0
method_00 = (
    "IPCC 2013 - biogenic CO2 0/0",
    "climate change",
    "GWP 100a"
)

# Load original -1/+1 method
if method_11 not in bd.methods:
    raise RuntimeError(
        f"Original method {method_11} does not exist."
    )

method_11_data = bd.Method(method_11)
cf_11_data = method_11_data.load()

# 0/0 from original method
new_cf_data = []

for flow_key, cf in cf_11_data:

    flow = bd.get_activity(flow_key)
    name = flow["name"].lower()

    # Set the two biogenic CO2 flows to zero
    if name in [
        "carbon dioxide, from soil or biomass stock",
        "carbon dioxide, to soil or biomass stock"
    ]:
        new_cf = 0.0

    else:
        # Keep all other characterization factors unchanged
        new_cf = cf

    new_cf_data.append((flow_key, new_cf))

# Create or replace the 0/0 method
method_00_data = bd.Method(method_00)

if method_00 in bd.methods:
    print("\n0/0 method already exists. Replacing it...")
    method_00_data.deregister()

method_00_data.register()
method_00_data.write(new_cf_data)

print("\n0/0 method created successfully:")
print(method_00)

# Check that both methods exist
if method_11 not in bd.methods:
    raise RuntimeError(
        "The original -1/+1 method does not exist."
    )

if method_00 not in bd.methods:
    raise RuntimeError(
        "The new 0/0 method was not created correctly."
    )

print("\nBoth GWP methods are available:")
print("  - -1/+1:", method_11)
print("  - 0/0:", method_00)

# Load both sets of characterization factors
cf_11_data = bd.Method(method_11).load()
cf_00_data = bd.Method(method_00).load()

# Convert -1/+1 factors to dataframe
rows_11 = []

for flow_key, cf in cf_11_data:

    flow = bd.get_activity(flow_key)

    rows_11.append({
        "Name": flow["name"],
        "Categories": "; ".join(
            flow.get("categories", [])
        ),
        "Unit": flow["unit"],
        "Characterization factor": cf
    })

df_11 = pd.DataFrame(rows_11)

# Convert 0/0 factors to dataframe
rows_00 = []

for flow_key, cf in cf_00_data:

    flow = bd.get_activity(flow_key)

    rows_00.append({
        "Name": flow["name"],
        "Categories": "; ".join(
            flow.get("categories", [])
        ),
        "Unit": flow["unit"],
        "Characterization factor": cf
    })

df_00 = pd.DataFrame(rows_00)

# Export both methods to the same excel file
methods_table = []

for m in bd.methods:
    methods_table.append({"Method": str(m)})

df_methods = pd.DataFrame(methods_table)

# Export methods and characterization factors to the same Excel file
gwp_file_path = output_path / "LCA_methods_IPCC2013_factors.xlsx"

with pd.ExcelWriter(gwp_file_path, engine="openpyxl") as writer:
    df_methods.to_excel(writer, sheet_name="LCA_methods", index=False)
    df_11.to_excel(writer, sheet_name="-1+1", index=False)
    df_00.to_excel(writer, sheet_name="0-0", index=False)

print("\nCharacterization factors Excel created:")
print(gwp_file_path)