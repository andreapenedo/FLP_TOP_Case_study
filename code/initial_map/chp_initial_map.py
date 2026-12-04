
"""
Initial map of the CHP supply chain.

This script generates a geographical map of cooperatives and
potential industrial heat customers in the study area, including
Les Garrigues, Segrià, and Urgell.

Inputs
------
chp_data.json
    Cooperative and industrial customer location data.

SHP/
    Geographical shapefiles used to represent administrative
    boundaries.

Outputs
-------
CHP_initialmap.png
    Initial geographical map of the CHP supply chain.
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Add the code directory to the Python import path
sys.path.insert(0, str(PROJECT_ROOT / "code"))

from territorial_scale.hierarchicalmap import HierarchicalMapPlotter

# Results folder
results_folder = PROJECT_ROOT / "results" / "chp"
results_folder.mkdir(parents=True, exist_ok=True)

# Geographical shapefiles
shp_dir = PROJECT_ROOT / "data" / "SHP"

# Initialize map
m = HierarchicalMapPlotter(
    shp_dir=str(shp_dir),
    epsg=4326
)

# Load case study data
with (PROJECT_ROOT / "data" / "chp_data.json").open(
    "r", encoding="utf-8"
) as f:
    parameters = json.load(f)

coops = parameters["cooperatives"]
clients = parameters["clients"]

# Generate initial supply chain map
scope = m.plot_map(
    suppliers=coops,
    customers=clients,
    regions=["Garrigues", "Segrià", "Urgell"],
    target_level="regions",
    plot_layers={"municipalities": True},
    figsize=(10, 10),
    show=False,
)

# Remove coordinate axes
ax = plt.gca()
ax.set_xlabel("")
ax.set_ylabel("")
ax.set_xticks([])
ax.set_yticks([])

# Save map
plt.savefig(
    results_folder / "CHP_initialmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()