
"""
Capital expenditure (CAPEX) estimation for process systems.

Equipment costs are retrieved from BioSTEAM unit operations.
Total capital investment is estimated using equipment-based
cost factors and annualized using a capital recovery factor.
"""

import pandas as pd

__all__ = (
    'get_equipment_costs',
    'calculate_capex',
    'export_capex_excel',
    'capital_recovery_factor',
)


def capital_recovery_factor(rate: float, lifetime_years: int) -> float:
    """
    Calculate the annual capital recovery factor.

    Parameters
    ----------
    rate : float
        Annual discount rate (fraction).
    lifetime_years : int
        Plant lifetime (years).

    Returns
    -------
    float
        Annual capital recovery factor.
    """
    if lifetime_years <= 0:
        raise ValueError("lifetime_years must be positive")
    if rate < 0:
        raise ValueError("discount rate cannot be negative")
    if rate == 0:
        return 1.0 / lifetime_years

    growth = (1.0 + rate) ** lifetime_years
    return rate * growth / (growth - 1.0)


def get_equipment_costs(system):
    """
    Retrieve equipment purchase costs from a process system.

    Parameters
    ----------
    system : bst.System
        BioSTEAM process system.

    Returns
    -------
    pandas.DataFrame
        Equipment costs by unit operation.
    """
    data = []

    for u in system.units:
        if hasattr(u, 'baseline_purchase_costs') and u.baseline_purchase_costs:
            for k, v in u.baseline_purchase_costs.items():
                Ceq = v
                Ceqf = u.purchase_costs.get(k, v)

                data.append({
                    "Unit": u.ID,
                    "Equipment": k,
                    "Ceq (€)": Ceq,
                    "Ceqf (€)": Ceqf
                })

    return pd.DataFrame(
        data,
        columns=["Unit", "Equipment", "Ceq (€)", "Ceqf (€)"]
    )


def calculate_capex(
    system,
    process_type="fluids",
    plant_lifetime=20,
    discount_rate=0.0,
    equipment_currency_to_eur=1.0,
):
    """
    Estimate total and annualized capital expenditure.

    Parameters
    ----------
    system : bst.System
        BioSTEAM process system.
    process_type : str
        Process category used to select cost factors.
        Defaults to 'fluids'.
    plant_lifetime : int
        Plant lifetime (years).
    discount_rate : float
        Annual discount rate (fraction).
    equipment_currency_to_eur : float
        Currency conversion factor for equipment costs.

    Returns
    -------
    results : dict
        Capital expenditure breakdown.
    df_eq : pandas.DataFrame
        Equipment cost breakdown.
    """
    df_eq = get_equipment_costs(system)

    if equipment_currency_to_eur <= 0:
        raise ValueError("equipment_currency_to_eur must be positive")

    Ceq = df_eq["Ceq (€)"].sum() * equipment_currency_to_eur
    Ceqf = df_eq["Ceqf (€)"].sum() * equipment_currency_to_eur

    # Factors
    if process_type == "fluids":
        factors = {
            "fFER": 0.4,
            "fPIP": 0.7,
            "fINST": 0.2,
            "fELEC": 0.1,
            "fUTIL": 0.5,
            "fOS": 0.2,
            "fBUILD": 0.2,
            "fSP": 0.1,
            "fDEC": 1,
            "fCONT": 0.4,
            "fWC": 0.7
        }
    else:
        factors = {
            "fFER": 0.5,
            "fPIP": 0.2,
            "fINST": 0.1,
            "fELEC": 0.1,
            "fUTIL": 0.2,
            "fOS": 0.2,
            "fBUILD": 0.3,
            "fSP": 0.1,
            "fDEC": 0.8,
            "fCONT": 0.3,
            "fWC": 0.6
        }

    # Direct costs
    CD = (
        Ceqf +
        factors["fFER"] * Ceq +
        factors["fPIP"] * Ceqf +
        factors["fINST"] * Ceq +
        factors["fELEC"] * Ceq +
        factors["fUTIL"] * Ceq +
        factors["fOS"] * Ceq +
        factors["fBUILD"] * Ceq +
        factors["fSP"] * Ceq
    )

    # Indirect costs
    CI = (
        factors["fDEC"] * Ceq +
        factors["fCONT"] * Ceq
    )

    # Fixed costs
    CF = CD + CI

    # Working capital
    WC = factors["fWC"] * Ceq

    # CAPEX
    CAPEX = CF + WC
    crf = capital_recovery_factor(discount_rate, plant_lifetime)
    CAPEX_year = CAPEX * crf

    results = {
        "Ceq": Ceq,
        "Ceqf": Ceqf,
        "CD": CD,
        "CI": CI,
        "CF": CF,
        "WC": WC,
        "CAPEX": CAPEX,
        "Capital recovery factor": crf,
        "Annual CAPEX": CAPEX_year,
    }

    return results, df_eq


def export_capex_excel(results, df_eq, filename="capex.xlsx"):
    """
    Export capital expenditure results to an Excel file.

    Parameters
    ----------
    results : dict
        CAPEX results.
    df_eq : pandas.DataFrame
        Equipment cost breakdown.
    filename : str
        Output Excel filename.
    """
    df_summary = pd.DataFrame(
        list(results.items()),
        columns=["Concept", "€"]
    )

    with pd.ExcelWriter(filename) as writer:
        df_summary.to_excel(
            writer, sheet_name="Summary", index=False
        )
        df_eq.to_excel(
            writer, sheet_name="Equipment", index=False
        )

    print(f"CAPEX exported to {filename}")