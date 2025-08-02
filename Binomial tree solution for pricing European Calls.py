# -*- coding: utf-8 -*-
"""
Created on Wed Jul 30 09:18:55 2025

@author: Adrian.ph689

Description
-----------
This code calculates the price of a European call option using the Binomial Tree method.
"""

import numpy as np
import time

#%% Binomial Tree method

def Binomial_Tree(t, S0, T, K, r, sigma, i):
    """
    Approximates the value of a European Call option using the Binomial Tree method.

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
    i : int
        Resolution parameter - time step / num coin flips.

    Returns
    -------
    V0 : float
        The option's current value at time=t.
        
    """
    # Defining variables
    dt = (T - t) / i                    # time step
    u = np.exp(sigma * np.sqrt(dt))     # up factor using Cox-Ross-Rubenstein (CRR) model
    d = 1/u                             # down factor using the CRR model
    p = (np.exp(r * dt) - d) / (u - d)  # risk-neutral probability of heads
    
    # Creating the exponent tree for the stock tree
    exp_tree = np.arange(i+1)
    exp_tree = np.resize(exp_tree, (i+1, i+1))
    exp_tree = exp_tree - exp_tree.T * 2
    
    S = np.triu(S0 * u ** exp_tree)  # stock tree
    
    # Creating the European call tree
    V = np.zeros_like(S)
    V[:, 0] = np.maximum(S[:, -1] - K, 0)
    
    start_time = time.time()    # begin time for loop
    
    for idx in range(1, len(V)):
        
        if time.time() - start_time > TIME_LIMIT:   # to prevent code from running too long
            break
        
        V[idx:, idx] = (p * V[idx-1:-1, idx-1] + (1-p) * V[idx:, idx-1]) * np.exp(-r * dt)
    V0 = V[-1, -1]  # Getting the initial option value
    
    return V0, V

#%% Variables

# Constant variables
sigma = 0.2 # annualised volatility of stock
S0 = 100    # initial price of the stock (£)
t = 0       # initial time (years)
K = 110     # strike price of stock at expiry (£)
T = 1       # time until expiry (years)
r = 0.05    # annualised risk-free interest rate

N = 252     # num time steps (1 step = 1 trading day/year)

# Test variable
i = 500
TIME_LIMIT = 30 # max time per I

V0, V = Binomial_Tree(t, S0, T, K, r, sigma, i)