
"""
Distance calculation and transportation cost models.

This module provides reusable methods to calculate geographical
distances and transportation costs for biomass supply chains
and industrial heat distribution networks.

Three distance calculation methods are supported:
    - Geodesic distance (WGS84 ellipsoid).
    - Haversine distance (spherical approximation).
    - Euclidean distance (local equirectangular approximation).

A tortuosity factor can be applied to approximate actual
transportation distances from geographical distances.

Transportation models
---------------------

Biomass transportation:
    C_biomass = d * c_biomass

Pipeline investment:
    CAPEX_pipeline = d * c_pipeline

Annualized pipeline investment:
    CAPEX_annual = CAPEX_pipeline * CRF

Pipeline variable transportation cost:
    C_heat = d * c_heat

Capital recovery factor:
    CRF = r * (1 + r)^n / ((1 + r)^n - 1)

For r = 0:
    CRF = 1 / n

where:
    d           Transportation distance (km).
    c_biomass   Biomass transportation cost (€/t·km).
    c_pipeline  Pipeline investment cost (€/km).
    c_heat      Variable heat transportation cost (€/kWh·km).
    r           Annual discount rate.
    n           Investment lifetime (years).

Classes
-------
BaseDistance
    Calculates and stores the distance between two coordinates.

TruckTransportationCost
    Calculates biomass transportation costs based on distance
    and a unit cost per tonne-kilometre.

PipelineTransportationCost
    Calculates pipeline investment costs, annualized investment
    costs, and variable heat transportation costs.

Inputs
------
origin_coords, destiny_coords
    Latitude and longitude coordinates in decimal degrees.

distance_method
    Distance calculation method: geodesic, haversine, or euclidean.

tortuosity_factor
    Multiplicative factor applied to geographical distance.

Transport and economic parameters
    Unit transportation costs, pipeline investment costs,
    investment lifetime, and discount rate.

Outputs
-------
- Transportation distance (km).
- Biomass transportation cost (€/t).
- Pipeline investment cost (€/connection).
- Annualized pipeline investment cost (€/year).
- Variable heat transportation cost (€/kWh).

Notes
-----
Geographical distances do not represent actual road or pipeline
routes unless an appropriate tortuosity factor is applied.

Pipeline investment costs are returned as initial capital costs
unless the annualized method is explicitly called.

The default discount rate is zero, corresponding to straight-line
annualization over the specified investment lifetime.
"""

from math import asin, cos, radians, sin, sqrt
from geopy.distance import geodesic

# Capital recovery factor
def capital_recovery_factor(rate: float, lifetime_years: int) -> float:
    """
    Calculate the annual capital recovery factor (CRF).

    Parameters
    ----------
    rate : float
        Annual discount rate (decimal).
    lifetime_years : int
        Investment lifetime (years).

    Returns
    -------
    float
        Annual capital recovery factor (1/year).

    Notes
    -----
    A zero discount rate corresponds to straight-line
    annualization: CRF = 1 / lifetime_years.
    """
    if lifetime_years <= 0:
        raise ValueError("lifetime_years must be positive")

    if rate < 0:
        raise ValueError("discount rate cannot be negative")

    if rate == 0:
        return 1.0 / lifetime_years

    growth = (1.0 + rate) ** lifetime_years

    return rate * growth / (growth - 1.0)


class BaseDistance:
    """
    Calculate and store the distance between two locations.

    Parameters
    ----------
    origin_coords : tuple
        Origin coordinates (latitude, longitude).
    destiny_coords : tuple
        Destination coordinates (latitude, longitude).
    distance_method : str, optional
        Distance method: geodesic, haversine, or euclidean.
        Default is geodesic.
    tortuosity_factor : float, optional
        Multiplicative distance correction factor.
        Default is 1.0.

    Attributes
    ----------
    distance_km : float
        Calculated distance between locations (km).
    """

    def __init__(
        self,
        origin_coords,
        destiny_coords,
        distance_method="geodesic",
        tortuosity_factor=1.0
    ):
        self.origin_coords = origin_coords
        self.destiny_coords = destiny_coords
        self.distance_method = distance_method
        self.tortuosity_factor = tortuosity_factor

        self.distance_km = self._compute_distance()

    def _compute_distance(self):
        """
        Calculate geographical distance in kilometres.
        """
        if self.distance_method == "geodesic":
            return (
                geodesic(
                    self.origin_coords,
                    self.destiny_coords
                ).km
                * self.tortuosity_factor
            )

        elif self.distance_method == "haversine":
            lat1, lon1 = map(radians, self.origin_coords)
            lat2, lon2 = map(radians, self.destiny_coords)

            dlat = lat2 - lat1
            dlon = lon2 - lon1

            a = (
                sin(dlat / 2) ** 2
                + cos(lat1)
                * cos(lat2)
                * sin(dlon / 2) ** 2
            )

            return (
                2 * 6371.0088 * asin(sqrt(a))
                * self.tortuosity_factor
            )

        elif self.distance_method == "euclidean":
            lat1, lon1 = map(radians, self.origin_coords)
            lat2, lon2 = map(radians, self.destiny_coords)

            x = (lon2 - lon1) * cos((lat1 + lat2) / 2)
            y = lat2 - lat1

            return (
                6371.0088 * sqrt(x * x + y * y)
                * self.tortuosity_factor
            )

        else:
            raise ValueError("Invalid distance method")

    def get_distance(self):
        """
        Return the calculated distance (km).
        """
        return self.distance_km


class TruckTransportationCost(BaseDistance):
    """
    Calculate biomass transportation costs.

    The unit transportation cost is calculated as:

        C = distance_km * cost_per_ton_km

    Parameters
    ----------
    origin_coords : tuple
        Origin coordinates (latitude, longitude).
    destiny_coords : tuple
        Destination coordinates (latitude, longitude).
    distance_method : str, optional
        Distance calculation method.
    cost_per_ton_km : float, optional
        Biomass transportation cost (€/t·km).
        Default is 0.05.
    tortuosity_factor : float, optional
        Distance correction factor.

    Returns
    -------
    cost_per_ton()
        Transportation cost per tonne (€/t).
    """

    def __init__(
        self,
        origin_coords,
        destiny_coords,
        distance_method="geodesic",
        cost_per_ton_km=0.05,
        tortuosity_factor=1.0
    ):
        super().__init__(
            origin_coords,
            destiny_coords,
            distance_method,
            tortuosity_factor
        )

        self.cost_per_ton_km = cost_per_ton_km

    def cost_per_ton(self):
        """
        Return biomass transportation cost (€/t).
        """
        return self.get_distance() * self.cost_per_ton_km


class PipelineTransportationCost(BaseDistance):
    """
    Calculate pipeline investment and heat distribution costs.

    The model includes:
        - Initial pipeline investment (€/connection).
        - Annualized pipeline investment (€/year).
        - Variable heat distribution cost (€/kWh).

    Parameters
    ----------
    origin_coords : tuple
        Origin coordinates (latitude, longitude).
    destiny_coords : tuple
        Destination coordinates (latitude, longitude).
    distance_method : str, optional
        Distance calculation method.
    capex_per_km : float, optional
        Pipeline investment cost (€/km).
        Default is 50000.
    loss_cost_per_kwh_km : float, optional
        Variable distribution cost (€/kWh·km).
        Default is 0.02.
    tortuosity_factor : float, optional
        Distance correction factor.
    """

    def __init__(
        self,
        origin_coords,
        destiny_coords,
        distance_method="geodesic",
        capex_per_km=50000,
        loss_cost_per_kwh_km=0.02,
        tortuosity_factor=1.0
    ):
        super().__init__(
            origin_coords,
            destiny_coords,
            distance_method,
            tortuosity_factor
        )

        self.capex_per_km = capex_per_km
        self.loss_cost_per_kwh_km = loss_cost_per_kwh_km

    def capex_per_connection(self):
        """
        Return initial pipeline investment (€/connection).
        """
        return self.capex_per_km * self.get_distance()

    def annualized_capex_per_connection(
        self,
        lifetime_years=20,
        discount_rate=0.0
    ):
        """
        Return annualized pipeline investment (€/year).

        Applies the capital recovery factor to the
        initial pipeline investment.
        """
        return (
            self.capex_per_connection()
            * capital_recovery_factor(
                discount_rate,
                lifetime_years
            )
        )

    def opex_per_kWh_km(self):
        """
        Return distance-adjusted variable heat distribution
        cost (€/kWh).
        """
        return (
            self.loss_cost_per_kwh_km
            * self.get_distance()
        )
