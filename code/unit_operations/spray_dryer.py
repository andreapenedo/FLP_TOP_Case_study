"""
Code adapted from BioSTEAM (https://biosteam.readthedocs.io/), under the University of
Illionois/NCSA Open Sourece License.
Copyright (c) 2019-2023 BioSTEAM Development Group. All rights reserved.
"""

import biosteam as bst
from thermosteam import separations as sep

__all__ = (
    "SprayDryer",
)

class SprayDryer(bst.Unit):
    """
    Create a spray dryer for drying solids.

    This class simulates a dryer, accounting for its evaporation capacity, design and cost.
    The mass balance uses the moisture content in flows to equal input and ouputs.

    Parameters
    ----------
    ID: str
        Name of the unit operation.

    ins: tuple
        List of input streams:
        * [0] solid flow with high humidity
    
    outs: tuple
        List of output streams:
        * [0] dryed solids
        * [1] evaporated water

    Attributes
    ----------
    moisture_content: float
        Humidity content of the flow (fraction)
    """

    _N_ins = 1
    _N_outs = 2
    _units = {
        'Evaporation rate': 'kg/s',
        'Heat duty': 'kJ/hr'
    }

    def _init(self,
              moisture_content = 0.10,
              dryer_efficiency = 0.80, # From Piccinno et al. (2016)
              latent_heat_kj_per_kg = 2257.0,
    ):
        """
        Initialize the properties.
        """
        self. moisture_content = moisture_content
        self.dryer_efficiency = dryer_efficiency
        self.latent_heat_kj_per_kg = latent_heat_kj_per_kg

        self._base_cost = None
        self._base_evaporation_capacity = None
        self._base_n_cost = None
        self._CE_base = None

        self.heat_utilities = []

    def _run(self):
        """
        """
        # Define the streams
        Feed = self.ins[0]
        Dryed, Water = self.outs
        Dryed.copy_like(Feed)

        # Remove all water first
        Water.copy_flow(Dryed, 'Water', remove=True)

        # Adjust final moisture
        sep.adjust_moisture_content(Dryed, Water, self.moisture_content)
        Water.phase = 'g'
        Dryed.phase = 's'
        Feed.phase = 's'

    def _design(self):
        Dryed, Water = self.outs

        evap_rate = Water.get_total_flow('kg/hr')
        self.design_results['Evaporation rate'] = evap_rate / 3600

        # Energy demand 
        if not 0 < self.dryer_efficiency <= 1:
            raise ValueError("dryer_efficiency must lie in (0, 1]")
        Q = evap_rate * self.latent_heat_kj_per_kg / self.dryer_efficiency
        self.design_results['Heat duty'] = Q

        steam = bst.settings.get_heating_agent('low_pressure_steam')
        self.heat_utilities.clear()
        self.add_heat_utility(
            unit_duty=Q,
            T_in=373.15,
            agent=steam,
        )

    @property
    def base_cost(self):
        """
        """
        if self._base_cost is None:
            self._base_cost = 2000000 # USD from: Rules of Thumb
        return self._base_cost

    @base_cost.setter
    def base_cost(self, value):
        """
        """
        self._base_cost = value

    @property
    def base_evaporation_capacity(self):
        """
        """
        if self._base_evaporation_capacity is None:
            self._base_evaporation_capacity = 1 # kg/s from: Rules of Thumb
        return self._base_evaporation_capacity
    
    @base_evaporation_capacity.setter
    def base_evaporation_capacity(self, value):
        """
        """
        self._base_evaporation_capacity = value
    
    @property
    def base_n_cost(self):
        """
        """
        if self._base_n_cost is None:
            self._base_n_cost = 0.42 # From: Rules of Thumb
        return self._base_n_cost
    
    @base_n_cost.setter
    def base_n_cost(self, value):
        """
        """
        self._base_n_cost = value
    
    @property
    def CE_base(self):
        if self._CE_base is None:
            self._CE_base = 1000
        return self._CE_base
    
    @CE_base.setter
    def CE_base(self, value):
        """
        """
        self._CE_base = value
    
    def _cost(self):
        """
        """
        # Load all the design parameters needed
        Evaporation_Rate = self.design_results['Evaporation rate']

        # Calculate the design cost for the spray dryer: Including instrumentation, pressure nozzle atomization, residence time about 16 s,
        # access platform, support steel, air preheater, feed system, fan, motor and drive and dust collectors. Tin = 150ºC and Tout = 75ºC
        Spray_Dryer_Purchase_Cost = self.base_cost * (Evaporation_Rate/self.base_evaporation_capacity) ** self.base_n_cost
        self.baseline_purchase_costs['Spray Dryer'] = Spray_Dryer_Purchase_Cost

        # The material, pressure and temperature factor are assumed to be 1
        self.F_D['Spray Dryer'] = self.F_M['Spray Dryer'] = self.F_P['Spray Dryer'] = 1

        # The bare module factor which account for installation cost is calculated as the sum of delivery, installation, piping, instrumentation and controls
        Delivery = 0.10
        Installation = 0.60 # Dryer
        Instrumentation_Control = 0.50
        Piping = 0.31 # Solid-fluid

        # Calculate the bare module with percentages from Peters: Plant Design and Economics for Chemical Engineers
        Bare_Module = (1 + (Delivery + Installation +  Instrumentation_Control + Piping))
        self.F_BM['Spray Dryer'] = Bare_Module

        # Scale the cost using CEPCI
        CE_base = self.CE_base
        self.baseline_purchase_costs['Spray Dryer'] *= bst.CE/CE_base