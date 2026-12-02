"""
ME 203 Project - Flashover in a battery storage room (zone model)
Layout only: fill in the TODOs yourself.
"""

import numpy as np
import math
import matplotlib.pyplot as plt
from scipy.optimize import minimize   # imported, not used yet


# ----------------------------------------------------------------------
# 1. INPUTS (from the handout)
# ----------------------------------------------------------------------
L       = 4.0      # room length (m)
d       = 4.0      # room depth (m)
H_T     = 3.3      # room height (m)
W_L     = 1.0      # louvre width (m)  (sill at floor level)
H_L     = 0.4      # louvre height (m)
A_v     = 0.25     # ceiling vent area (m^2)
C_d     = 0.6      # vent discharge coefficient (-)
h_k     = 12.0     # wall heat loss coefficient (W/m^2.K)
Q_kW    = 600.0    # fire heat release rate (kW)  <- plume correlation needs kW
Q_W     = Q_kW * 1e3   # same, in W              <- energy balance needs W
t_b     = 35.0     # burn duration (s)
T_inf_C = 27.0     # ambient temperature (deg C)
T_inf   = T_inf_C + 273.15   # ambient temperature (K)  <- use K in all formulas
rho_inf = 1.2      # ambient air density (kg/m^3)
c_p     = 1000.0   # specific heat of air/smoke (J/kg.K)
T_FO_C  = 550.0    # flashover smoke temperature (deg C)
T_FO    = T_FO_C + 273.15
g       = 9.81     # gravity (m/s^2)


# ----------------------------------------------------------------------
# 2. GEOMETRY
# ----------------------------------------------------------------------
def heat_loss_area():
    """A_T: walls + floor + ceiling internal area minus the vent (m^2)."""

    A_t = 2 * (L * H_T) + 2 * (d * H_T) + 2 * (L * d) - A_v

    return A_t


A_T = A_T = heat_loss_area()


# ----------------------------------------------------------------------
# 3. BUILDING BLOCKS (functions of H_s and T_s)
# ----------------------------------------------------------------------
def rho_smoke(T_s):
    """Smoke density (kg/m^3) from the ideal gas relation. T_s in K."""
    rho_s = rho_inf * T_inf / T_s
    return rho_s


def m_dot_plume(H_s):
    """Plume entrainment flow (kg/s). Remember Q in kW here."""
    m_p = 0.071 * Q_kW ** (1/3) * (H_s) ** (5/3)
    return m_p


def m_dot_vent(H_s, T_s):
    """Smoke flow out of the ceiling vent (kg/s)."""
    m_v = C_d * A_v * np.sqrt(2 * g * rho_smoke(T_s) * (rho_inf - rho_smoke(T_s)) *  (H_T - H_s))
    return m_v


def mass_balance_residual(H_s, T_s):
    """f(H_s) = m_dot_plume - m_dot_vent. Zero when the mass balance holds."""
    diff_mv_mp = m_dot_plume(H_s) - m_dot_vent(H_s, T_s)
    return diff_mv_mp



def smoke_mass(H_s, T_s):
    """m_s: mass of the smoke layer (kg)."""
    volume_smoke_layer = L * d * (H_T - H_s)
    mass_smoke_layer = rho_smoke(T_s) * volume_smoke_layer
    return mass_smoke_layer

def coefficients(H_s, T_s):
    """Return a, b, for given H_s and T_s."""
    # While battery is burning. 0 < t <= t_b
    a = Q_W / (smoke_mass(H_s, T_s) * c_p)

    b = (m_dot_plume(H_s) * c_p + h_k * A_T) / (smoke_mass(H_s, T_s) * c_p)

    return a, b


# ----------------------------------------------------------------------
# 4. ITERATION (part d)
# ----------------------------------------------------------------------
H_s_guess   = H_T / 2          # initial interface height (m)
T_s_inf_guess = T_inf + 300.0  # initial steady-state smoke temp guess (K)

n_iter = 3                     # number of passes (check convergence)
history = []                   # store (i, H_s, T_s_inf, a, b, theta_inf, tau)

H_s, T_s_inf = H_s_guess, T_s_inf_guess

# solving for Hs using mass balance Mdotp - Mdotv = 0
for i in range(1, n_iter + 1):
    # TODO 1: solve mass_balance_residual(H_s, T_s_inf) = 0 for H_s
    #         (this is where you will call minimize)

    result = minimize(lambda x: (m_dot_plume(x[0]) - m_dot_vent(x[0], T_s_inf))**2,
                  x0=[H_s],
                  bounds=[(H_L, H_T)])

    H_s = result.x[0]   # updated value for smoke height
    
    # TODO 2: check H_L <= H_s < H_T and that the residual is ~0

    if not (H_L <= H_s < H_T):
        print(f"i={i}: H_s={H_s:.3f} m is outside [{H_L}, {H_T}), stopping")
        break


    mass_balance = m_dot_plume(H_s) - m_dot_vent(H_s, T_s_inf) # updated mass balance

    if not math.isclose(mass_balance, 0, abs_tol=1e-6):
        print(f"i={i}: new mass balance {mass_balance:.2e} kg/s is not ~0, stopping")
        break

    # TODO 3: a, b, theta_inf, tau = coefficients(H_s, T_s_inf)

    a, b = coefficients(H_s, T_s_inf)

    theta_inf = a/b
    tau = 1/b



    # TODO 4: T_s_inf = T_inf + theta_inf   (update for next pass)

    T_s_inf = T_inf + theta_inf

    # TODO 5: history.append(...)
    history.append([i, H_s, T_s_inf, a, b, theta_inf, tau])
    
    pass


# ----------------------------------------------------------------------
# 5. CLOSED-FORM SOLUTION (part c)
# ----------------------------------------------------------------------
def theta_of_t(t, theta_inf, tau):
    """Temperature rise theta(t) in K: burning phase, then decay phase."""
    t = np.asarray(t, dtype=float)

    theta_burning = theta_inf * (1 - np.exp(-t / tau)) # while 0 < t <= t_b

    theta_max = theta_inf * (1 - np.exp(-t_b / tau))
    theta_cooling = theta_max * np.exp(-(t - t_b) / tau) # when t > t_b

    return np.where(t > t_b, theta_cooling, theta_burning)


def T_s_of_t_C(t, theta_inf, tau):
    """Smoke layer temperature in deg C."""
    return T_inf_C + theta_of_t(t, theta_inf, tau)


# ----------------------------------------------------------------------
# 6. PLOT (part d)
# ----------------------------------------------------------------------
# t = np.linspace(0, t_end, N)   # TODO: choose t_end so the room nears ambient
# T_C = T_s_of_t_C(t, theta_inf, tau)
# plt.plot(t, T_C)
# plt.axhline(T_s_inf - 273.15, ls="--")   # steady-state line
# plt.xlabel("t (s)"); plt.ylabel("T_s (deg C)")
# plt.show()


# ----------------------------------------------------------------------
# 7. SENSITIVITY (part e): wrap section 4 in a function
# ----------------------------------------------------------------------
# def run_model(h_k=h_k, A_v=A_v, H_T=H_T):
#     """Run the full iteration and return t, T_C, theta_max."""
#     # TODO
#     ...
#
# Loop over ranges of h_k, A_v, H_T and compare against T_FO_C.