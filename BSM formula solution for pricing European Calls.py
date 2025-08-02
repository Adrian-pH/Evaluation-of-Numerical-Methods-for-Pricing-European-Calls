# -*- coding: utf-8 -*-
"""
Created on Tue Jul 29 16:03:23 2025

@author: Adrian.ph689

Description
-----------
This code calculates the price of a European call option using the Black-Scholes-merton formula.
"""

import numpy as np
from scipy.stats import norm

#%% Function Definitions

def BSM_formula(t, S0, T, K, r, sigma):
    """
    Calculates the exact value of a European Call option using the BSM formula.

    Parameters
    ----------
    t : float
        Initial time (usually 0).
    S0 : int
        Stock's initial value.
    T : float
        Expiry date (years)
    K : int
        Strike price.
    r : float
        Annualised risk-free interest rate.
    sigma : float
        Stock's annualised volatility.

    Returns
    -------
    V0 : float
        The option's current value at time=t.
        
    """
    x = S0/K
    tau = T - t
    d1 = (np.log(x) + (r + 0.5*sigma**2) * tau) / (sigma * np.sqrt(tau))    #d1 term in the BSM formula
    d2 = d1 - sigma * np.sqrt(tau)                                          #d2 term in the BSM formula
    V0 = S0 * norm.cdf(d1) - K*np.exp(-r * tau) * norm.cdf(d2)              #BSM formula
    return V0
    

#%% Variables

# Constant variables
sigma = 0.2 # annualised volatility of stock
S0 = 100    # initial price of the stock (£)
t = 0       # initial time (years)
K = 110     # strike price of stock at expiry (£)
T = 1       # time until expiry (years)
r = 0.05    # annualised risk-free interest rate

N = 252     # num time steps (1 step = 1 trading day/year)

#%% Computing Option Price

V0 = BSM_formula(t, S0, T, K, r, sigma)