
"""
Spatial visualization of the optimized decentralized CHP supply chain.

This script generates a geographical map of the optimal facility
location and transportation network obtained from the economic
optimization of the centralized combined heat and power (CHP)
configuration for two-phase olive pomace valorization.

The map represents biomass suppliers, the selected CHP facility,
industrial heat customers, biomass transportation flows, and
steam distribution connections.

The optimization results are imported from the corresponding
MILP model, while geographical information is retrieved from
the case study data and regional shapefiles.

Map components
--------------
- Biomass suppliers: Olive oil cooperatives supplying olive pomace.
- CHP facility: Optimal plant location selected by the MILP model.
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

MILP optimization results
    Facility selection variables (y), biomass transportation
    variables (x), and steam distribution variables (steam).

Regional shapefiles
    Administrative boundaries used to represent the study area.

Visualization methodology
-------------------------
- The geographical map is generated using BioBuilders.
- Biomass and steam connections are represented as straight lines
  between their origin and destination coordinates.
- Only transportation flows with positive optimized values
  are displayed.
- Geographic coordinates are initially defined in EPSG:4326.
- Transportation lines are projected into EPSG:3035.
- Biomass connections are represented by green dashed lines.
- Steam connections are represented by blue dashed lines.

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
import pulp
import geopandas as gpd
import matplotlib.pyplot as plt

from pathlib import Path
from shapely.geometry import LineString, Point
from matplotlib.lines import Line2D

PROJECT_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(PROJECT_ROOT / "code"))

from territorial_scale.hierarchicalmap import HierarchicalMapPlotter
from territorial_scale.chp.NAC.chp_decentralized_partial import y, x, steam

# Load case study data
with (PROJECT_ROOT / "data" / "chp_data.json").open("r", encoding="utf-8") as f:
    data = json.load(f)

coops = data["cooperatives"]
clients = data["clients"]
plants = list(coops.keys())

# Output directory
results_folder = (PROJECT_ROOT/ "results" / "chp" / "NAC" / "decentralized" / "partial")
results_folder.mkdir(parents=True, exist_ok=True)

# Initialize geographical map
m = HierarchicalMapPlotter(shp_dir=str(PROJECT_ROOT / "data" / "SHP"), epsg=3035)

# Identify the optimal CHP facility
selected_plants = [p for p in plants if pulp.value(y[p]) > 0.5]

if len(selected_plants) != 1:
    raise ValueError(f"Expected one selected CHP plant, found: {selected_plants}")

selected_plant = selected_plants[0]

plant_dict = {
    selected_plant: {
        "lat": coops[selected_plant]["Latitude"],
        "lon": coops[selected_plant]["Longitude"]
    }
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

        if val is not None and val > 0:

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

        if val is not None and val > 0:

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

# Draw selected CHP plant above all map elements
plant_point = gpd.GeoSeries(
    [
        Point(
            coops[selected_plant]["Longitude"],
            coops[selected_plant]["Latitude"]
        )
    ],
    crs="EPSG:4326"
).to_crs(epsg=3035)

plant_x = plant_point.iloc[0].x
plant_y = plant_point.iloc[0].y

ax.scatter(
    plant_x,
    plant_y,
    marker="*",
    s=300,
    color="red",
    edgecolor="black",
    linewidth=0.8,
    zorder=100
)

# Legend and coordinate axes
legend_elements = [
    Line2D([0], [0], marker="o", color="none",
           markerfacecolor="green", markeredgecolor="green",
           markersize=9, label="Suppliers"),

    Line2D([0], [0], marker="*", color="none",
           markerfacecolor="red", markeredgecolor="black",
           markersize=13, label="CHP plant"),

    Line2D([0], [0], marker="^", color="none",
           markerfacecolor="blue", markeredgecolor="blue",
           markersize=9, label="Customers"),

    Line2D([0], [0], color="green", linestyle="--",
           linewidth=2, label="Biomass flow"),

    Line2D([0], [0], color="blue", linestyle="--",
           linewidth=2, label="Steam flow")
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
output_file = results_folder / "chp_decentralized_partial_map.png"

plt.savefig(output_file, dpi=300, bbox_inches="tight")

plt.close(fig)

print(f"Map exported to: {output_file}")