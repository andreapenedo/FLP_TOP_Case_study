
"""
Operating expenditure (OPEX) estimation for process systems.

Annual operating costs are estimated from raw material
consumption, labor requirements, fixed operating costs,
and management expenses.
"""

import json
import pandas as pd
import math

__all__ = (
    'load_json',
    'raw_material_cost',
    'labor_cost',
    'opex',
    'export_opex',
)

hours_year = 5856


def load_json(file):
    """
    Load data from a JSON file.

    Parameters
    ----------
    file : str
        Path to the JSON file.

    Returns
    -------
    dict
        Loaded JSON data.
    """
    with open(file) as f:
        return json.load(f)


def raw_material_cost(system, prices, operating_hours=None):
    """
    Calculate annual raw material costs.

    Parameters
    ----------
    system : bst.System
        BioSTEAM process system.
    prices : dict
        Raw material prices (€/kg).
    operating_hours : float, optional
        Annual operating hours.

    Returns
    -------
    float
        Annual raw material cost (€/year).
    """
    total = 0.0

    hrs = float(
        operating_hours
        if operating_hours is not None
        else getattr(system, "operating_hours", hours_year)
    )

    # Only external feeds are considered
    for stream in system.feeds:

        for chemical, price in prices.items():

            if chemical == "1":
                continue

            if chemical not in stream.chemicals.IDs:
                continue

            mass_flow = float(stream.imass[chemical])
            total += mass_flow * hrs * float(price)

    return total


def labor_cost(process_type, salary=38366):
    """
    Estimate annual labor costs.

    Parameters
    ----------
    process_type : str
        Process category.
    salary : float
        Annual salary per worker (€/year).

    Returns
    -------
    tuple
        Total, direct, and indirect labor costs (€/year).
    """
    table = {
        "fluid_continuous": 15,
        "fluids_batch": 16,
        "gas": 5,
        "solid_fluids": 15
    }

    workers = table.get(process_type, 15)

    direct = workers * salary
    indirect = math.ceil(0.15 * direct)

    return direct + indirect, direct, indirect


def opex(system, capex_results, prices, process_type,
         energy_balance=None):
    """
    Estimate annual operating expenditure.

    Parameters
    ----------
    system : bst.System
        BioSTEAM process system.
    capex_results : dict
        Results from calculate_capex().
    prices : dict
        Raw material prices (€/kg).
    process_type : str
        Process category used for labor estimation.
    energy_balance : optional
        Reserved for energy balance information.

    Returns
    -------
    results : dict
        Annual operating cost breakdown (€/year).
    df_util : pandas.DataFrame
        Utilities cost table (currently empty).
    """
    raw = raw_material_cost(system, prices)

    labor_total, direct, indirect = labor_cost(process_type)

    CF = capex_results["CF"]

    # Exploitation costs
    maintenance = 0.02 * CF
    insurance = 0.01 * CF
    taxes = 0.01 * CF
    lab = 0.10 * labor_total

    exploitation = (
        raw +
        labor_total +
        maintenance +
        insurance +
        taxes +
        lab
    )

    # Management costs
    admin = 0.15 * exploitation
    commercial = 0.02 * exploitation
    research = 0.02 * CF

    management = admin + commercial + research

    amortization = 0.0
    OPEX = exploitation + management

    results = {
        "Raw materials": raw,
        "Labor": labor_total,
        "Maintenance": maintenance,
        "Insurance": insurance,
        "Taxes": taxes,
        "Lab": lab,
        "Exploitation": exploitation,
        "Management": management,
        "Amortization (excluded from cash OPEX)": amortization,
        "OPEX": OPEX
    }

    df_util = pd.DataFrame()

    return results, df_util


def export_opex(results, df_util, filename="opex.xlsx"):
    """
    Export operating expenditure results to an Excel file.

    Parameters
    ----------
    results : dict
        OPEX results.
    df_util : pandas.DataFrame
        Utilities cost breakdown.
    filename : str
        Output Excel filename.
    """
    df = pd.DataFrame(
        list(results.items()),
        columns=["Concept", "€/year"]
    )

    with pd.ExcelWriter(filename) as writer:
        df.to_excel(
            writer, sheet_name="Summary", index=False
        )
        df_util.to_excel(
            writer, sheet_name="Utilities", index=False
        )

    print(f"OPEX exported to {filename}")