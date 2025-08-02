# -*- coding: utf-8 -*-
"""
Created on Fri Aug  1 10:26:14 2025

@author: Adrian.ph689

Description
-----------
Evaluation of numerical solutions for pricing a European Call option.
"""

import numpy as np
import time
import matplotlib.pyplot as plt
from scipy.stats import norm

#%% Black-Scholes-Merton formula (Analytical solution)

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
    
    return V0

#%% Finite Difference method

def Finite_Difference(t, S0, T, K, r, sigma, i):
    """
    Approximates the value of a European Call option using the Finite Difference method.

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
    S_max = 3*K                     # max S considered in mesh
    S = np.linspace(0, S_max, i+1)  # creating S axis
    
    N = 252                         # num time steps (1 step per trading in a year)
    tau = np.linspace(T, t, N+1)    # creating tau axis
    dtau = (T-t) / N                # time step
    
    # Creating the call matrix
    V = np.zeros((N+1, i+1))
    V[0, :] = np.maximum(S-K, 0)          # initial condition
    V[:, 0] = 0                           # boundary condition for S=0
    V[:, -1] = S_max - K*np.exp(-r * tau) # boundary condition for S=S_max 
    
    # Creating Crank-Nicolson coefficients
    idx = np.arange(1,i)
    alpha = dtau * (r * idx - sigma**2 * idx**2) / 4
    beta = dtau * (r + sigma**2 * idx**2) / 2
    gamma = dtau * (-r * idx - sigma**2 * idx**2) / 4
    
    A = alpha
    B = 1 + beta
    C = gamma
    D = -alpha
    E = 1 - beta
    F = -gamma
    
    start_time = time.time()    # begin time for loop
    
    # Solving for each time step
    for n in range(N):
        
        if time.time() - start_time > TIME_LIMIT:   # to prevent code from running too long
            break
        
        # Setting up matrix to solve
        M = np.zeros((i+1, i+1))
        M[0,0] = 1
        M[i,i] = 1
        
        # Setting up RHS vevctor with boundary conditions
        RHS = np.zeros(i+1)
        RHS[0] = 0
        RHS[i] = S_max - K * np.exp(-r * tau[n+1])
        
        # Populating matrix and RHS vector
        for j in range(1, i):
            M[j,j-1] = A[j-1]
            M[j,j] = B[j-1]
            M[j, j+1] = C[j-1]
            
            RHS[j] = D[j-1] * V[n,j-1] + E[j-1] * V[n,j] + F[j-1] * V[n,j+1]

        # Solve the tridiagonal system
        V[n + 1, :] = np.linalg.solve(M, RHS)
        V0 = np.interp(S0, S, V[-1])
    
    return V0

#%% Monte Carlo simulation

def Monte_Carlo(t, S0, T, K, r, sigma, i):
    """
    Approximates the value of a European Call option using Monte Carlo simulation.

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

    N = 252                       # num time steps (1 step per trading in a year)
    dt = (T-t) / N                # time step
    S_matrix = np.zeros((i, N+1)) # for storing GBM paths
    
    start_time = time.time()      # begin time for loop
    
    # Running i simulations
    for idx in range(i):
        
        if time.time() - start_time > TIME_LIMIT:   # to prevent code from running too long
            break
        
        S = np.zeros(N+1)                       # creating vector of stock values
        S[0] = S0
        Z = np.random.standard_normal(N)  # randommly sampled normal dist. vector
        
        # Populating S vector
        for j in range(1, N+1):
            S[j] = S[j-1] * np.exp((r - 0.5*sigma**2) * dt + sigma * np.sqrt(dt) * Z[j-1])
        S_matrix[idx] = S
        
    V = np.maximum(S_matrix[:, -1] - K, 0)
    V0 = np.exp(-r * (T-t)) * np.mean(V)
    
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

# Test variable
I = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 
     20, 30, 40, 50, 60, 70, 80, 90, 100, 
     200, 400, 600, 800, 1000, 
     2000, 4000, 6000, 8000, 10000]
TIME_LIMIT = 30 # max time (s) per I


#%% Calculating performance parameters for different methods

L = len(I)

V0_exact = np.full(L, BSM_formula(t, S0, T, K, r, sigma))

# V0 values (accuracy)
V0_BT = np.zeros(L)      # Binomial tree solutions
V0_FD = np.zeros(L)      # Finite difference solutions
V0_MC = np.zeros(L)      # Monte Carlo sim. solutions

# Computation times
t_BT = np.zeros(L)       # Binomial tree comp. times
t_FD = np.zeros(L)       # Finite difference comp. times
t_MC = np.zeros(L)       # Monte Carlo sim. comp. times

count = 0
for i in I:
    
    # Performance parameters for Binomial Tree
    t_start = time.time()
    V0_BT[count] = Binomial_Tree(t, S0, T, K, r, sigma, i)
    t_elapsed = time.time() - t_start
    t_BT[count] = t_elapsed
    
    # Performance parameters for Finite Difference
    t_start = time.time()
    V0_FD[count] = Finite_Difference(t, S0, T, K, r, sigma, i)
    t_elapsed = time.time() - t_start
    t_FD[count] = t_elapsed
    
    # Performance parameters for Monte Carlo sim.
    t_start = time.time()
    V0_MC[count] = Monte_Carlo(t, S0, T, K, r, sigma, i)
    t_elapsed = time.time() - t_start
    t_MC[count] = t_elapsed
    
    count += 1
    
# Calculating errors
error_BT = 100 * (V0_BT - V0_exact) / V0_exact   # Binomial tree errors
error_FD = 100 * (V0_FD - V0_exact) / V0_exact   # Finite difference errors
error_MC = 100 * (V0_MC - V0_exact) / V0_exact   # Monte Carlo sim. errors

#%% Plotting results

fig, axs = plt.subplots(2, 2, figsize=(12,8))

# Top left: Accuracy
axs[0, 0].plot(I, V0_exact, label='BSM formula', color='red')
axs[0, 0].plot(I, V0_BT, label='Binomial tree - time steps', color='blue')
axs[0, 0].plot(I, V0_FD, label='Finite difference - space steps', color='black')
axs[0, 0].plot(I, V0_MC, label='Monte Carlo sim. - num. sim.', color='green')
axs[0, 0].set_title('Solution Accuracy against Resolution Parameter')
axs[0, 0].set_xlabel('Resolution Parameter (I)')
axs[0, 0].set_xscale('log')
axs[0, 0].set_ylabel('Call Value (£)')
axs[0, 0].legend()

# Top right: Error
axs[0, 1].plot(I, abs(error_BT), label='Binomial tree - time steps', color='blue')
axs[0, 1].plot(I, abs(error_FD), label='Finite difference - space steps', color='black')
axs[0, 1].plot(I, abs(error_MC), label='Monte Carlo sim. - num. sim.', color='green')
axs[0, 1].set_title('Solution Error against Resolution Parameter')
axs[0, 1].plot([I[0], I[-1]], [0.1, 0.1], label='error = 0.1%', color='red', linestyle='--')
axs[0, 1].set_xlabel('Resolution Parameter (I)')
axs[0, 1].set_xscale('log')
axs[0, 1].set_ylabel('Error (%)')
axs[0, 1].set_yscale('log')
axs[0, 1].set_ybound(1e-4, 1e4)

# Bottom left: Elapsed time
axs[1, 0].plot(I, t_BT, label='Binomial tree - time steps', color='blue')
axs[1, 0].plot(I, t_FD, label='Finite difference - space steps', color='black')
axs[1, 0].plot(I, t_MC, label='Monte Carlo sim. - num. sim.', color='green')
axs[1, 0].plot([I[0], I[-1]], [3, 3], label='time = 3s', color='red', linestyle='--')
axs[1, 0].set_title('Solution Computation Time against Resolution Parameter')
axs[1, 0].set_xlabel('Resolution Parameter (I)')
axs[1, 0].set_xscale('log')
axs[1, 0].set_ylabel('Time (s)')
axs[1, 0].set_ybound(0, 30)

axs[1, 1].axis('off')
plt.tight_layout()
plt.show()