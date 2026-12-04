
"""
Spatial visualization of the optimized decentralized CHP supply chain.

This script generates a geographical map of the optimal facility
location and transportation network obtained from the environmental
optimization of the decentralized combined heat and power (CHP)
configuration for two-phase olive pomace valorization.

The map represents biomass suppliers, the selected CHP facility,
industrial heat customers, biomass transportation flows, and
steam distribution connections.

The optimization results are imported from the corresponding
environmental MILP model, while geographical information is
retrieved from the case study data and regional shapefiles.

Map components
--------------
- Biomass suppliers: Olive oil cooperatives supplying olive pomace.
- CHP facility: Optimal plant location selected by the environmental
  MILP model.
- Heat customers: Industrial facilities with potential heat demand.
- Biomass flows: Connections between cooperatives and the selected
  CHP facility with positive biomass transportation flows.
- Steam flows: Connections between the CHP facility and industrial
  customers receiving heat.
- Administrative boundaries: Municipalities within the selected
  study regions.

Inputs
------
CHP case study data
    Cooperative and industrial customer coordinates, together
    with the geographical information required for mapping.

Environmental MILP optimization results
    Facility selection variables (y), biomass transportation
    variables (x), and steam distribution variables (steam).

Regional shapefiles
    Administrative boundaries used to represent the study area.

Visualization methodology
-------------------------
- The geographical map is generated using HierarchicalMapPlotter.
- Biomass and steam connections are represented as straight lines
  between their origin and destination coordinates.
- Only transportation flows with positive optimized values
  are displayed.
- Geographic coordinates are initially defined in EPSG:4326.
- Transportation lines are projected into EPSG:3035.
- Biomass connections are represented by green dashed lines.
- Steam connections are represented by blue dashed lines.
- The selected CHP facility is highlighted with a red star.

Outputs
-------
- Geographical map of the optimized decentralized CHP network.
- PNG figure showing the selected facility, biomass suppliers,
  industrial heat customers, and transportation connections.

Notes
-----
This script performs visualization only. It does not formulate
or solve the optimization problem independently.

The displayed transportation connections represent geodesic
origin-destination links rather than actual road or pipeline routes.
"""

import json
import sys
import importlib.util

import pulp
import geopandas as gpd
import matplotlib.pyplot as plt

from pathlib import Path
from shapely.geometry import LineString, Point
from matplotlib.lines import Line2D

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(PROJECT_ROOT / "code"))

from territorial_scale.hierarchicalmap import HierarchicalMapPlotter

# Import environmental optimization results
model_file = (
    PROJECT_ROOT
    / "code"
    / "territorial_scale"
    / "chp"
    / "CF"
    / "0_0"
    / "chp_decentralized_partial_00.py"
)

if not model_file.is_file():
    raise FileNotFoundError(
        f"Environmental optimization script not found: {model_file}"
    )

spec = importlib.util.spec_from_file_location(
    "chp_decentralized_partial_00",
    model_file
)

if spec is None or spec.loader is None:
    raise ImportError(
        f"Unable to load environmental optimization script: {model_file}"
    )

optimization = importlib.util.module_from_spec(spec)
spec.loader.exec_module(optimization)

if pulp.LpStatus[optimization.model.status] != "Optimal":
    raise RuntimeError(
        "Environmental optimization did not reach an optimal solution."
    )

y = optimization.y
x = optimization.x
steam = optimization.steam

print("Environmental optimization results imported successfully.")

# Load case study data
data_file = PROJECT_ROOT / "data" / "chp_data.json"

with data_file.open("r", encoding="utf-8") as f:
    data = json.load(f)

coops = data["cooperatives"]
clients = data["clients"]
plants = list(coops.keys())

# Output directory
results_folder = (
    PROJECT_ROOT
    / "results"
    / "chp"
    / "CF"
    / "0_0"
    / "decentralized"
    / "partial"
)

results_folder.mkdir(parents=True, exist_ok=True)

# Initialize geographical map
m = HierarchicalMapPlotter(
    shp_dir=str(PROJECT_ROOT / "data" / "SHP"),
    epsg=3035
)

# Identify optimal CHP facility
selected_plants = [
    p for p in plants
    if pulp.value(y[p]) is not None
    and pulp.value(y[p]) > 0.5
]

if not selected_plants:
    raise ValueError("No active CHP facilities found.")

print("Selected CHP plants:", selected_plants)
print("Number of active CHP plants:", len(selected_plants))

plant_dict = {
    p: {
        "lat": coops[p]["Latitude"],
        "lon": coops[p]["Longitude"]
    }
    for p in selected_plants
}

# Generate base map
fig, ax = plt.subplots(figsize=(10, 10))

scope = m.plot_map(
    suppliers=coops,
    plants=plant_dict,
    customers=clients,
    regions=["Garrigues", "Segrià", "Urgell"],
    target_level="regions",
    plot_layers={"municipalities": True},
    show=False,
    ax=ax
)

# Biomass transportation flows
biomass_lines = []

for h in plants:
    for p in plants:

        val = pulp.value(x[(h, p)])

        if val is not None and val > 1e-6:

            if h == p:
                continue

            line = LineString([
                (
                    coops[h]["Longitude"],
                    coops[h]["Latitude"]
                ),
                (
                    coops[p]["Longitude"],
                    coops[p]["Latitude"]
                )
            ])

            biomass_lines.append(line)

if biomass_lines:

    gdf_bio = gpd.GeoDataFrame(
        geometry=biomass_lines,
        crs="EPSG:4326"
    ).to_crs(epsg=3035)

    gdf_bio.plot(
        ax=ax,
        linewidth=1.5,
        color="green",
        linestyle="--",
        zorder=8
    )

# Steam distribution flows
steam_lines = []

for p in plants:
    for k in clients:

        val = pulp.value(steam[(p, k)])

        if val is not None and val > 1e-6:

            line = LineString([
                (
                    coops[p]["Longitude"],
                    coops[p]["Latitude"]
                ),
                (
                    clients[k]["Longitude"],
                    clients[k]["Latitude"]
                )
            ])

            steam_lines.append(line)

if steam_lines:

    gdf_steam = gpd.GeoDataFrame(
        geometry=steam_lines,
        crs="EPSG:4326"
    ).to_crs(epsg=3035)

    gdf_steam.plot(
        ax=ax,
        linewidth=2,
        color="blue",
        linestyle="--",
        zorder=9
    )

# Highlight selected CHP facility
plant_points = gpd.GeoSeries(
    [
        Point(
            coops[p]["Longitude"],
            coops[p]["Latitude"]
        )
        for p in selected_plants
    ],
    crs="EPSG:4326"
).to_crs(epsg=3035)

for point in plant_points:
    ax.scatter(
        point.x,
        point.y,
        marker="*",
        s=300,
        color="red",
        edgecolor="black",
        linewidth=0.8,
        zorder=100
    )

# Legend
legend_elements = [

    Line2D(
        [0], [0],
        marker="o",
        color="none",
        markerfacecolor="green",
        markeredgecolor="green",
        markersize=9,
        label="Suppliers"
    ),

    Line2D(
        [0], [0],
        marker="*",
        color="none",
        markerfacecolor="red",
        markeredgecolor="black",
        markersize=13,
        label="CHP plant"
    ),

    Line2D(
        [0], [0],
        marker="^",
        color="none",
        markerfacecolor="blue",
        markeredgecolor="blue",
        markersize=9,
        label="Customers"
    ),

    Line2D(
        [0], [0],
        color="green",
        linestyle="--",
        linewidth=2,
        label="Biomass flow"
    ),

    Line2D(
        [0], [0],
        color="blue",
        linestyle="--",
        linewidth=2,
        label="Steam flow"
    )
]

ax.legend(
    handles=legend_elements,
    loc="upper right",
    fontsize=11,
    frameon=True
)

# Remove coordinate axes
ax.set_xlabel("")
ax.set_ylabel("")

ax.set_xticks([])
ax.set_yticks([])

# Save final map
output_file = (
    results_folder
    / "chp_decentralized_partial_00_map.png"
)

plt.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(f"Map exported to: {output_file}")