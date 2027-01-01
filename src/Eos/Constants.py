# -*- coding: utf-8 -*-
"""
Created on Fri May 22 18:32:59 2026

@author: adamalfieri
"""
import numpy as np
#------------------------------------------------------------------------------
# Fundamental physical constants
#------------------------------------------------------------------------------
q   = 1.60217662e-19 #Elementary charge, C
c   = 299792458      #Speed of light m/s
h   = 6.62607004e-34 #Planck, J * s
kb  = 1.3806485e-23  #Boltzmann constant, J/K
m0  = 9.10938356e-31 #rest mass of electrons, kg

#------------------------------------------------------------------------------
# Derived and commonly used constants
#------------------------------------------------------------------------------
T0      = 293
hbar    = h/(2*np.pi)

# Radiative values
h3c2    = h**3 * c**2
A_rad   =  q**4 / (4 * np.pi**2 * hbar**3 * c**2)

# eV scaling and wavelength conversion
heV     = h/q
hbareV  = hbar/q
h3c2_eV = heV**3*c**2 #eV*s*m**2
fac     = h*c/q
fac_nm  = fac*1e9
ke      = kb/q

# Sun stuff
theta_sun   = 0.5 * (32 / 60) * np.pi / 180  # radians
C_f1f2      = (2*np.pi)/(c**2*h**3)
C0          = np.float64( q**4 * C_f1f2 ) 
Cfull       = 1/(np.sin(theta_sun)**2) #max solar concentration
Tsun        = 5800 # K