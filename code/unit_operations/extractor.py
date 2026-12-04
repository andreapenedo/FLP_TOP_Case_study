"""
Code adapted from BioSTEAM (https://biosteam.readthedocs.io/), under the University of
Illionois/NCSA Open Sourece License.
Copyright (c) 2019-2023 BioSTEAM Development Group. All rights reserved.
"""

import biosteam as bst
from biosteam.units.design_tools import PressureVessel
from biobuilders.tools.mathtools.unitsdiameter import calculate_centrifuge_diameter
import numpy as np
import math

__all__ = (
    "ExtractionReactor",
)

class ExtractionReactor(bst.Unit):
    """
    Create an extraction reactor for solid-liquid extraction processes.

    This class simulates an extraction reactor, accounting for
    reaction or extraction transformations, heat and power
    requirements, equipment sizing, and capital costs.

    Parameters
    ----------
    ID : str
        Name of the unit operation.

    ins : tuple
        List of input streams:
        * [0] Solid feed
        * [1] Extraction solvent

    outs : tuple
        List of output streams:
        * [0] Extracted slurry

    Attributes
    ----------
    extract_reaction : bst.Reaction or bst.ReactionSystem
        Reaction or reaction system defining the extraction process.

    tau : float
        Residence time (h).

    operating_T : float
        Operating temperature (K). Defaults to 298.15 K.

    operating_P : float
        Operating pressure (Pa). Defaults to 101325 Pa.

    kW_per_m3 : float
        Volumetric power requirement (kW/m3).

    V_wf : float
        Reactor working volume fraction. Defaults to 0.80.

    V_max : float
        Maximum reactor volume (m3). Defaults to 80 m3.

    base_cost : float
        Reference equipment purchase cost (USD).

    base_volume : float
        Reference reactor volume (m3).

    base_n_cost : float
        Equipment cost scaling exponent.

    CE_base : float
        Reference cost index used for equipment cost adjustment.

    Notes
    -----
    The reactor volume is calculated from the volumetric flow
    rate and residence time, accounting for the working volume
    fraction. Heating and mixing power requirements are estimated
    from process conditions.

    Equipment purchase costs are estimated using a power-law
    scaling correlation and adjusted using the cost index.
    """

    _N_ins = 2
    _N_outs = 1

    _units = {
        'Reactor volume': 'm3',
        'Residence time (tau)': 'h',
        'Volumetric power': 'kW/m3',
    }

    def _init(self,
              extract_reaction: bst.Reaction | bst.ReactionSystem = None,
              tau: float = None,
              operating_T: float = None,
              operating_P: float = None,
              kW_per_m3: float = None,
              ):
        """
        """
        self.extract_react = extract_reaction
        self.tau = tau
        self.operating_T = operating_T if operating_T is not None else (273.15 + 25.0)
        self.operating_P = operating_P if operating_P is not None else 101325
        self.kW_per_m3 = kW_per_m3
        self._V_wf = None
        self._V_max = None
        self._base_cost = None
        self._base_volume = None
        self._base_n_cost = None
        self._CE_base = None
    
    def _run(self):
        """
        """
        # Define the inlet streams
        feed, solvent = self.ins

        # Define the outlet streams
        slurry, = self.outs

        # Mix the streams
        slurry.mix_from([feed, solvent])
        slurry.P = self.operating_P
        slurry.T = self.operating_T

        # Perform the reaction
        self.extract_react(slurry)

    @property
    def V_max(self):            # This value is selected because the range of the cost correlation is 3 - 90 m3
        """
        """
        if self._V_max is None:
            self._V_max = 80    #m3  
        return self._V_max
    
    @V_max.setter
    def V_max(self,value):
        """
        """
        self._V_max = value

    @property
    def V_wf(self):
        """
        """
        if self._V_wf is None:
            self._V_wf = 0.80
        return self._V_wf
    
    @V_wf.setter
    def V_wf(self,value):
        """
        """
        self._V_wf = value

    def _design(self):
        """
        """
        # Load the dictionary of results
        design = self.design_results

        # Load the input streams of the unit and mix them
        feed, solvent = self.ins

        # Load the parameters
        V_wf = self.V_wf
        tau = self.tau

        # Mix streams
        mixed = bst.Stream()
        mixed.mix_from([feed, solvent], energy_balance = True)
        
        # Calculate heat utility     
        Ti = mixed.T
        Tf = self.operating_T
        Cpi = mixed.Cp

        mixed.T = self.operating_T
        mixed.P = self.operating_P

        Cpf = mixed.Cp
        duty = ((Cpf + Cpi)/2) * mixed.F_mass * (Tf - Ti)
        self.add_heat_utility(duty, T_in = Ti, T_out = Tf)

        # Calculate reactor volume
        inputs_F_Vol = mixed.F_vol
        V_0 = inputs_F_Vol * tau

        # Calculate power utility
        if self.kW_per_m3 is not None:
            volumetric_power = self.kW_per_m3
            power = volumetric_power * V_0
        else:
            raise ValueError("kW_per_m3 must be provided to calculate power requirements."
                             "In case you have no data, use `agitator_volumetric_power_determination`"
                             "to stimate the volumetric power.")

        self.add_power_utility(power)

        # Add the reactor volume
        design['Reactor volume'] = V_0/V_wf

        # Add volumetric power
        design['Volumetric power'] = volumetric_power

        # Add tau
        design['Residence time (tau)'] = tau
    
    @property
    def base_cost(self):
        """
        """
        if self._base_cost is None:
            self._base_cost = 75000     # USD
        return self._base_cost   

    @base_cost.setter
    def base_cost(self, value):
        """
        """
        self._base_cost = value

    @property
    def base_volume(self):
        """
        """
        if self._base_volume is None:
            self._base_volume = 3.0    # m3
        return self._base_volume
    
    @base_volume.setter
    def base_volume(self, value):
        """
        """
        self._base_volume = value

    @property
    def base_n_cost(self):
        """
        """
        if self._base_n_cost is None:
            self._base_n_cost = 0.53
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
            self._CE_base = 1000.0
        return self._CE_base
    
    @CE_base.setter
    def CE_base(self, value):
        """
        """
        self._CE_base = value
    
    def _cost(self):
        """
        """
        # Load all the design parameters needed to calculate the costs
        V_Tank = self.design_results['Reactor volume']

        # Calculate the baseline purchase cost for the mixing tank
        ## The base cost accounts for jacketed agitated vessel.
        ## Reference: Rules of the Thumb in Engineering Practice: Appendix D / DOI: 10.1002/9783527611119.
        Mixing_Tank_Purchase_Cost = self.base_cost * (V_Tank/self.base_volume)**self.base_n_cost
        self.baseline_purchase_costs['Mixing Tank'] = Mixing_Tank_Purchase_Cost

        ## The material, pressure and temperature factors are assumed to be 1
        self.F_D['Mixing Tank'] = self.F_M['Mixing Tank'] = self.F_P['Mixing Tank'] = 1

        ## The Bare module factor which account for installation costs is calculated as the sum of delivery, installation,
        ## piping, instrumentation and controls. The percentages are obtained from the Chapter 6 of the next book:
        ## Peters, Max S, Klaus D Timmerhaus, and Ronald E West. Plant Design and Economics for Chemical Engineers. 5th ed International. New York: McGraw-Hill, 2004.
        ### Factors
        Delivery = 0.10
        Installation = 0.60             # Metal tanks
        Instrumentation_Control = 0.50
        Piping = 0.31                   # Solid-Fluid   
        ### Calculate the bare module
        Bare_Module = (1 + (Delivery + Installation + Instrumentation_Control + Piping))
        self.F_BM['Mixing Tank'] = Bare_Module

        ## Scale the costs using CEPCI
        self.baseline_purchase_costs['Mixing Tank'] *= bst.CE/self.CE_base