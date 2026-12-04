
"""
Spatial visualization of the optimized decentralized OPO supply chain.

This script generates a geographical map of the optimal facility
location and transportation network obtained from the economic
optimization of the olive pomace oil (OPO) production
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
- OPO facilities: Active plants selected by the MILP model.
- Heat customers: Industrial facilities with potential heat demand.
- Biomass flows: Connections between cooperatives and OPO facilities
  with positive biomass transportation flows.
- Steam flows: Connections between OPO facilities and industrial
  customers receiving heat.
- Administrative boundaries: Municipalities within the study regions.

Inputs
------
opo_data.json
    Cooperative locations, industrial park locations, and
    industrial heat customer coordinates.

MILP optimization results
    Facility selection variables (y), biomass transportation
    variables (x), and steam distribution variables (steam).

SHP/
    Geographical shapefiles representing administrative boundaries.

Visualization methodology
-------------------------
- The geographical map is generated using HierarchicalMapPlotter.
- Candidate facility locations include cooperatives and
  industrial parks.
- Multiple OPO facilities may be selected.
- Only transportation flows with positive optimized values
  are displayed.
- Biomass connections are represented by green dashed lines.
- Steam connections are represented by blue dashed lines.
- Selected OPO facilities are highlighted with red stars.
- Geographic coordinates are transformed from EPSG:4326 to EPSG:3035.
- Plant symbols are drawn above all other map elements.
- Coordinate labels and axis ticks are removed.

Outputs
-------
- Geographical map of the optimized decentralized OPO network.
- PNG figure showing the selected facility, biomass suppliers,
  industrial heat customers, and transportation connections.

Notes
-----
This script visualizes the results of the MILP optimization.
It does not independently formulate or solve the optimization problem.

Transportation connections represent straight origin-destination
lines rather than actual road or pipeline routes.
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
from territorial_scale.opo.NAC.opo_decentralized_partial import y, x, steam

# Load case study data
with (PROJECT_ROOT / "data" / "opo_data.json").open("r", encoding="utf-8") as f:
    data = json.load(f)

coops = data["cooperatives"]
polygons = data["polygons"]
clients = data["clients"]

plants = list(coops.keys()) + list(polygons.keys())
biomass_sources = list(coops.keys())

# Output directory
results_folder = (PROJECT_ROOT / "results" / "opo" / "NAC" / "decentralized" / "partial")
results_folder.mkdir(parents=True, exist_ok=True)

# Initialize geographical map
m = HierarchicalMapPlotter(shp_dir=str(PROJECT_ROOT / "data" / "SHP"), epsg=3035)

# Auxiliary coordinate functions
def coords(p):
    """
    Return longitude and latitude for a candidate facility.

    Parameters
    ----------
    p : str
        Cooperative or industrial park identifier.

    Returns
    -------
    tuple
        (longitude, latitude) in EPSG:4326.
    """
    if p in coops:
        return (
            coops[p]["Longitude"],
            coops[p]["Latitude"]
        )

    return (
        polygons[p]["Longitude"],
        polygons[p]["Latitude"]
    )

def coords_dict(p):
    """
    Return coordinates in the format required by the map plotter.
    """
    if p in coops:
        return {
            "lat": coops[p]["Latitude"],
            "lon": coops[p]["Longitude"]
        }

    return {
        "lat": polygons[p]["Latitude"],
        "lon": polygons[p]["Longitude"]
    }

# Identify active OPO facilities
selected_plants = [p for p in plants if pulp.value(y[p]) is not None and pulp.value(y[p]) > 0.5]

if not selected_plants:
    raise ValueError("No OPO facility selected in the solution.")

active_plants = {p: coords_dict(p) for p in selected_plants}

# Generate base map
fig, ax = plt.subplots(figsize=(10, 10))

scope = m.plot_map(
    suppliers=coops,
    plants=active_plants,
    customers=clients,
    regions=["Garrigues", "Segrià", "Urgell"],
    target_level="regions",
    plot_layers={"municipalities": True},
    show=False,
    ax=ax
)

# Biomass transportation flows
biomass_lines = []

for h in biomass_sources:
    for p in plants:

        val = pulp.value(x[(h, p)])

        if val is not None and val > 1e-6:

            line = LineString([
                coords(h),
                coords(p)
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
                coords(p),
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

# Draw selected OPO facilities above all map elements
plant_points = gpd.GeoSeries(
    [
        Point(*coords(p))
        for p in selected_plants
    ],
    crs="EPSG:4326"
).to_crs(epsg=3035)

ax.scatter(
    plant_points.x,
    plant_points.y,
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
        label="OPO plants"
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
    results_folder / "opo_decentralized_partial_map.png"
)

plt.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(f"Map exported to: {output_file}")
