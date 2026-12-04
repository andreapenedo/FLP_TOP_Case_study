"""
Code adapted from BioSTEAM (https://biosteam.readthedocs.io/), under the University of
Illionois/NCSA Open Sourece License.
Copyright (c) 2019-2023 BioSTEAM Development Group. All rights reserved.
"""

import biosteam as bst

__all__ = ('BiomassCHP',)

class BiomassCHP(bst.Unit): 
    """
    Create a biomass Combined Heat and Power (CHP) unit.

    Produces steam (heat) and electricity from biomass combustion.

    This class simulates a biomass CHP, accounting for its steam generation, design and cost.
    
    Parameters
    ----------
    ID: str
        Name of the unit operation.
      
    ins: tuple
        List of input streams.
        * [0]: Biomass feed that will be burned.
        * [1]: Water.
        * [2]: Air or oxygen-rich gas.

    outs: tuple
        List of output streams.
        * [0]: Total emissions produced.
        * [1]: Steam.
        * [3]: Ash disposal.

    Attributes
    ---------
    boiler_efficiency: float, optional
        Boiler efficiency for conversion of fuel energy into steam [fraction]. Default is 0.80.
    
    heat_fraction: float, optional
        Fraction of energetic production that it is transformed into steam. Default is 0.50.

    electricity_fraction: float, optional
        Fraction of energetic production that goes to electricity. Default is 0.35.
        
    LHV: float, optional
        Lower heating value of biomass feed [kJ/kg].
    
    elemental_composition: dict, optional
        Mass fractions of elements in the combustible portion of biomass (e.g., {'C': 0.5, 'H': 0.06,
        'O': 0.44, 'N': 0.01, 'S': 0.001})  .

    h_steam: float, optional
        Enthalpy of the produced steam [kJ/kg]. Default is 2706 kJ/kg (low pressure steam, 2 bar, 120ºC).
    
    h_water: float, optional
        Enthalpy of the input water [kJ/kg]. Default is 105 kJ/kg (saturated water at 25ºC).
    
    T_water_in: float, optional
        Temperature of the input water [K]. Default is 298.15 K (25ºC).
    
    P_steam: float, optional
        Pressure of the produced steam [Pa]. Default is 202650 Pa (2 bar).
    
    T_steam: float, optional
        Temperature of the produced steam [K]. Default is 393.13 (120ºC).
    """
    
    _N_ins = 3
    _N_outs = 3
    _units = {'Steam flow produced': 'kg/hr',
              'Electricity produced': 'kW',
              'Heat produced': 'kW'
              }
    
    def __init__(self, ID = '', ins = None, 
                 outs = ('Emissions',
                       'Steam',
                       'Ash'),
                 thermo = None, *,
                 boiler_efficiency = 0.80,
                 heat_fraction = 0.50,
                 electricity_fraction = 0.35,
                 LHV = None,
                 elemental_composition = None,
                 h_steam = 2706, # kJ/kg default for low pressure steam at 2 bar and 120ºC, from HYSYS,
                 h_water = 105, # kJ/kg default for saturated water at 25ºC (1 atm), from HYSYS,
                 T_water_in = 298.15, # K default (25ºC for water)
                 P_steam = 202650, # Pa default (for steam)
                 T_steam = 393.15, # K default (120ºC for steam)
                 condensate_return_fraction = 0.0,
                 excess_air_fraction = 0.0,
                 moisture_evaporation_enthalpy = 2442.0,
        ):
        
        super().__init__(ID, ins, outs, thermo)       
        self.boiler_efficiency = boiler_efficiency
        self.heat_fraction = heat_fraction
        self.electricity_fraction = electricity_fraction
        self.LHV = LHV
        self.elemental_composition = elemental_composition # (dict, fractions)
        self.h_steam = h_steam
        self.h_water = h_water 
        self.T_water_in = T_water_in
        self.P_steam = P_steam
        self.T_steam = T_steam
        self.condensate_return_fraction = condensate_return_fraction
        self.excess_air_fraction = excess_air_fraction
        self.moisture_evaporation_enthalpy = moisture_evaporation_enthalpy

    def _init(self):
        """
        Initialize the properties.
        """
        self._base_cost = None
        self._base_produced_steam = None
        self._base_n_cost = None
        self._CE_base = None

        self.utilities = []
        self.heat_utilities = []
        self.power_utility = bst.PowerUtility()
    
    @property
    def emissions(self):
        return self.outs[0]
    
    @property 
    def steam(self):
        return self.outs[1]
    
    @property
    def ash(self):
        return self.outs[2]
  
    @property
    def biomass(self):
        return self.ins[0]

    @property
    def makeup_water(self):
        return self.ins[1]

    @property
    def air(self):
        return self.ins[2]
      
    def _run(self):
        """Perform mass and energy balances for one simulation step."""
        if self.LHV is None or self.LHV <= 0:
            raise ValueError("LHV must be a positive dry-combustible-basis value [kJ/kg]")
        if self.elemental_composition is None:
            raise ValueError("elemental_composition is required")
        if not 0 <= self.condensate_return_fraction <= 1:
            raise ValueError("condensate_return_fraction must lie in [0, 1]")
        if self.excess_air_fraction < 0:
            raise ValueError("excess_air_fraction cannot be negative")
        if self.heat_fraction + self.electricity_fraction > 1:
            raise ValueError("Heat + electricity fraction cannot exceed 1")

        biomass = self.biomass
        biomass.phase = 's'
        self.makeup_water.phase = 'l'
        self.air.phase = 'g'
        self.emissions.phase = 'g'
        self.steam.phase = 'g'
        self.ash.phase = 's'

        self.emissions.empty()
        self.steam.empty()
        self.ash.empty()
        self.makeup_water.empty()
        self.air.empty()

        ash_mass = float(biomass.imass['Ash'])
        feed_water_mass = float(biomass.imass['Water'])
        dry_combustible_mass = biomass.F_mass - ash_mass - feed_water_mass

        if dry_combustible_mass < -1e-9:
            raise ValueError("Biomass water + ash exceeds total feed mass")
        dry_combustible_mass = max(0.0, dry_combustible_mass)
        self.ash.imass['Ash'] = ash_mass

        gross_fuel_energy = self.LHV * dry_combustible_mass
        moisture_penalty = self.moisture_evaporation_enthalpy * feed_water_mass
        net_fuel_energy = max(0.0, gross_fuel_energy - moisture_penalty)
        available_energy = self.boiler_efficiency * net_fuel_energy
        heat_energy = available_energy * self.heat_fraction
        electricity_energy = available_energy * self.electricity_fraction

        delta_h = self.h_steam - self.h_water
        if delta_h <= 0:
            raise ValueError("h_steam must be greater than h_water")
        steam_mass = heat_energy / delta_h
        self.steam.imass['Water'] = steam_mass
        self.steam.T = self.T_steam
        self.steam.P = self.P_steam

        ec = self.elemental_composition
        if sum(float(ec.get(i, 0.0)) for i in ('C', 'H', 'O', 'N', 'S')) > 1.000001:
            raise ValueError("Elemental mass fractions cannot sum to more than one")
        C = ec.get('C', 0) * dry_combustible_mass
        H = ec.get('H', 0) * dry_combustible_mass
        S = ec.get('S', 0) * dry_combustible_mass
        N = ec.get('N', 0) * dry_combustible_mass
        O = ec.get('O', 0) * dry_combustible_mass

        oxygen_stoich = max(0.0, C * (32/12) + H * 8 + S - O)
        oxygen_supplied = oxygen_stoich * (1.0 + self.excess_air_fraction)
        nitrogen_air = oxygen_supplied / 0.232 * 0.768 if oxygen_supplied else 0.0
        self.air.imass['O2'] = oxygen_supplied
        self.air.imass['N2'] = nitrogen_air

        self.emissions.imass['CO2'] = C * (44/12)
        self.emissions.imass['SO2'] = S * 2.0
        self.emissions.imass['Water'] = H * 9.0 + feed_water_mass
        self.emissions.imass['N2'] = nitrogen_air + N
        self.emissions.imass['O2'] = oxygen_supplied - oxygen_stoich

        self.makeup_water.imass['Water'] = steam_mass * (
            1.0 - self.condensate_return_fraction
        )

        self.elec_produced = electricity_energy / 3600.0
        self.heat_produced = heat_energy / 3600.0
        self.q_losses = (gross_fuel_energy - heat_energy - electricity_energy) / 3600.0

    def _design(self):
        """
        """
        Design = self.design_results
        Design['Steam flow produced'] = self.steam.F_mass
        Design['Electricity produced'] = self.elec_produced
        Design['Heat produced'] = self.heat_produced

        self.power_utility.production = self.elec_produced
        self.heat_utilities.clear()
        steam_utility = bst.HeatUtility()
        steam_utility.duty = -self.heat_produced * 3600.0
        self.heat_utilities.append(steam_utility)

    @property
    def base_cost(self):
        """
        """
        if self._base_cost is None:
            self._base_cost = 500000 # USD from: Rules of Thumb
        return self._base_cost
    
    @base_cost.setter
    def base_cost(self, value):
        """
        """
        self._base_cost = value
    
    @property
    def base_produced_steam(self):
        """
        """
        if self._base_produced_steam is None:
            self._base_produced_steam = 9720 # kg/hr from. Rules of Thumb
        return self._base_produced_steam
    
    @base_produced_steam.setter
    def base_produced_steam(self, value):
        """
        """
        self._base_produced_steam = value
    
    @property
    def base_n_cost(self):
        """
        """
        if self._base_n_cost is None:
            self._base_n_cost = 0.92 # From: Rules of Thumb
        return self._base_n_cost
    
    @base_n_cost.setter
    def base_n_cost(self, value):
        """
        """
        self._base_n_cost = value

    @property
    def CE_base(self):
        """
        """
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
        Produced_Steam = self.design_results['Steam flow produced']

        # Calculate the baseline purchase cost for the biomass boiler: Water tube with fire tube for smaller size, 1.5 MPa
        # with boiler, burner, fan, deaerator, chemical injection, stack, integral piping, instrument.
        Biomass_Boiler_Baseline_Cost = self.base_cost * (Produced_Steam/self.base_produced_steam) ** self.base_n_cost
        self.baseline_purchase_costs['Biomass Boiler'] = Biomass_Boiler_Baseline_Cost

        # The material, pressure and temperature factor are assumed to be 1
        self.F_D['Biomass Boiler'] = 1
        self.F_M['Biomass Boiler'] = 1
        self.F_P['Biomass Boiler'] = 1

        # The bare module factor which account for installation cost is calculated as the sum of delivery, installation, piping, instrumentation and controls
        Delivery = 0.10
        Installation = 0.50 # Assumed
        Instrumentation_Control = 0.5
        Piping = 0.31 # Solid-fluid

        # Calculate the bare module with percentages from Peters: Plant Design and Economics for Chemical Engineers
        Bare_Module = (1 + (Delivery + Installation + Instrumentation_Control + Piping))
        self.F_BM['Biomass Boiler'] = Bare_Module

        # Scale the cost using CEPCI
        CE_base = self.CE_base
        self.baseline_purchase_costs['Biomass Boiler'] *= bst.CE/CE_base
