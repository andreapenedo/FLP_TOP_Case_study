
"""
Initial map of the OPO supply chain.

This script generates a geographical map of cooperatives,
potential industrial plants, and thermal energy customers
in Les Garrigues, Segrià, and Urgell.

Inputs
------
opo_data.json
    Cooperative, industrial plant, and customer locations.

SHP/
    Geographical shapefiles for administrative boundaries.

Outputs
-------
OPO_initialmap.png
    Initial geographical map of the OPO supply chain.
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
results_folder = PROJECT_ROOT / "results" / "opo"
results_folder.mkdir(parents=True, exist_ok=True)

# Geographical shapefiles
shp_dir = PROJECT_ROOT / "data" / "SHP"

m = HierarchicalMapPlotter(
    shp_dir=str(shp_dir),
    epsg=3035
)

# Load the data
with (PROJECT_ROOT / "data" / "opo_data.json").open(
    "r", encoding="utf-8"
) as f:
    parameters = json.load(f)

coops = parameters["cooperatives"]
clients = parameters["clients"]
polygons = parameters["polygons"]

# Select the scope for the map
scope = m.plot_map(
    suppliers=coops,
    plants=polygons,
    customers=clients,
    regions=["Garrigues", "Segrià", "Urgell"],
    target_level="regions",
    plot_layers={"municipalities": True},
    figsize=(10, 10),
    show=False
)

# Remove axis labels and ticks
ax = plt.gca()
ax.set_xlabel("")
ax.set_ylabel("")
ax.set_xticks([])
ax.set_yticks([])

# Rename legend entry
legend = ax.get_legend()

if legend is not None:
    for text in legend.get_texts():
        if text.get_text() == "Plants":
            text.set_text("Industrial parks")

# Save map
plt.savefig(
    results_folder / "OPO_initialmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("OPO initial map exported.")