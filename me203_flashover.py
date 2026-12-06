"""
ME 203 Project - Flashover in a battery storage room
"""

import numpy as np
import math
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import pandas as pd
from scipy.optimize import minimize   # imported, not used yet

# Aptos for every piece of text, including $...$ math (subscripts, italics).
# Aptos is a Microsoft cloud font: Windows keeps it in a font cache folder with
# numbered file names that matplotlib doesn't scan, so register those files here.
import glob, os
from matplotlib import font_manager as fm

for f in glob.glob(os.path.expandvars(
        r"%LOCALAPPDATA%\Microsoft\FontCache\4\CloudFonts\Aptos\*.ttf")):
    fm.fontManager.addfont(f)

FONT = "Aptos" if any(f.name == "Aptos" for f in fm.fontManager.ttflist) else "DejaVu Sans"
if FONT != "Aptos":
    print("Aptos not found (open Word/Excel once so Windows downloads it); using DejaVu Sans")
plt.rcParams["font.family"] = FONT
plt.rcParams["mathtext.fontset"] = "custom"
plt.rcParams["mathtext.rm"] = FONT
plt.rcParams["mathtext.it"] = f"{FONT}:italic"
plt.rcParams["mathtext.bf"] = f"{FONT}:bold"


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


A_T = heat_loss_area()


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

a0, b0 = coefficients(H_s_guess, T_s_inf_guess)
history.append([0, H_s_guess, T_s_inf_guess, a0, b0, a0/b0, 1/b0])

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

    print(f"i={i}  H_s={H_s:.2f} m  T_s_inf={T_s_inf-273.15:.2f} C  "
          f"resid={mass_balance:.2e}  a={a:.2f}  b={b:.4f}  "
          f"theta_inf={theta_inf:.2f} K  tau={tau:.2f} s")

    pass


# Round output values: 2 decimals except b (4 decimals)
df = pd.DataFrame(history, columns=["i","H_s","T_s_inf","a","b","theta_inf","tau"])
df = df.round({"H_s": 2, "T_s_inf": 2, "a": 2, "b": 4,
               "theta_inf": 2, "tau": 2})
print(df)
df.to_csv("iterations.csv", index=False)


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
t_end = t_b + 5 * tau                       # ~5 time constants after burnout -> near ambient
t = np.linspace(0, t_end, 1000)
t = np.sort(np.append(t, t_b))              # make sure t_b is exactly on the grid
T_C = T_s_of_t_C(t, theta_inf, tau)

burn  = t <= t_b                            # growth phase
decay = t >= t_b                            # cooling phase (shares the t_b point, so no gap)

c_burn  = "#de2828"                         # soft red
c_decay = "#2596be"                         # soft blue

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(t[burn],  T_C[burn],  color=c_burn,  lw=2.5, label="Growth (burning)")
ax.plot(t[decay], T_C[decay], color=c_decay, lw=2.5, label="Decay (cooling)")
ax.axhline(T_s_inf - 273.15, color="gray", ls="--", lw=1,
           label=fr"Steady state $T_{{s,\infty}}$ = {T_s_inf - 273.15:.0f} °C")
ax.axvline(t_b, color="gray", ls=":", lw=1, label=f"Burnout $t_b$ = {t_b:.0f} s")

# mark the peak temperature (reached at burnout, t = t_b)
i_max = np.argmax(T_C)
t_peak, T_peak = t[i_max], T_C[i_max]
ax.plot(t_peak, T_peak, "o", color="black", ms=6, zorder=5)
ax.annotate(f"$T_{{max}}$ = {T_peak:.1f} °C at t = {t_peak:.0f} s",
            xy=(t_peak, T_peak), xytext=(10, 0), textcoords="offset points",
            ha="left", va="bottom", fontsize=10)

ax.set_xlabel("t (s)")
ax.set_ylabel(r"$T_s$ (°C)")
ax.set_title("Temperature of Smoke Layer Over Time")
ax.set_xlim(0, t_end)
ax.xaxis.set_major_locator(MultipleLocator(5))
ax.grid(alpha=0.25)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig("smoke_temperature.png", dpi=300)
plt.show()


# ----------------------------------------------------------------------
# 7. SENSITIVITY (part e): wrap section 4 in a function
# ----------------------------------------------------------------------
from scipy.optimize import brentq
from matplotlib import cm, colors as mcolors


def run_model(h_k=h_k, A_v=A_v, H_T=H_T, tol=1e-9, max_iter=200):
    """Full model (sections 3-5) for one set of parameters.

    Iterates H_s <-> T_s_inf to convergence. Returns a dict with H_s, tau,
    theta_inf, T_max_C, ... or None if there is no valid solution
    (no vent, or the interface would sit below the louvre top H_L).
    """
    if H_T <= H_L or A_v <= 0:
        return None

    A_T_ = 2 * L * H_T + 2 * d * H_T + 2 * L * d - A_v
    T_s_inf_ = T_inf + 300.0                       # same starting guess as section 4

    for _ in range(max_iter):
        rho_s = rho_inf * T_inf / T_s_inf_

        def resid(H_s):                            # m_dot_plume - m_dot_vent
            m_p = 0.071 * Q_kW ** (1/3) * H_s ** (5/3)
            m_v = C_d * A_v * np.sqrt(2 * g * rho_s * (rho_inf - rho_s) * (H_T - H_s))
            return m_p - m_v

        if resid(H_L) > 0:                         # mass balance has no root in [H_L, H_T)
            return None
        H_s_ = brentq(resid, H_L, H_T)

        m_s = rho_s * L * d * (H_T - H_s_)
        m_p = 0.071 * Q_kW ** (1/3) * H_s_ ** (5/3)
        a_ = Q_W / (m_s * c_p)
        b_ = (m_p * c_p + h_k * A_T_) / (m_s * c_p)
        theta_inf_, tau_ = a_ / b_, 1 / b_

        T_new = T_inf + theta_inf_
        converged = abs(T_new - T_s_inf_) < tol
        T_s_inf_ = T_new
        if converged:
            break

    theta_max_ = theta_inf_ * (1 - np.exp(-t_b / tau_))   # peak is reached at burnout
    return dict(H_s=H_s_, theta_inf=theta_inf_, tau=tau_,
                T_s_inf_C=T_s_inf_ - 273.15, T_max_C=T_inf_C + theta_max_)


# parameter ranges requested for the sensitivity study
PARAMS = {
    "h_k": dict(sym="$h_k$", design=h_k, lo=0.0,  hi=30.0, label=r"$h_k$ (W/m$^2$·K)",
                title=r"wall heat-loss coefficient $h_k$", fname="hk", unit="W/m2.K"),
    "A_v": dict(sym="$A_v$", design=A_v, lo=0.01, hi=1.0,  label=r"$A_v$ (m$^2$)",
                title=r"ceiling vent area $A_v$", fname="Av", unit="m2"),   # lo > 0: no vent -> no solution
    "H_T": dict(sym="$H_T$", design=H_T, lo=0.4,  hi=10.0, label=r"$H_T$ (m)",
                title=r"room height $H_T$", fname="HT", unit="m"),
}
N_CURVES = 7
cmap_grey = mcolors.LinearSegmentedColormap.from_list(
    "light_to_dark", ["#d4d4d4", "#0d0d0d"])    # light grey -> near black
c_design = "#2596be"

report = []                                     # threshold lines, printed after the loop
t_plot = np.linspace(0, t_end, 800)             # same time window as the design plot
design_run = run_model()


def sweep(name, values):
    """Run the model for each value of one parameter, skipping invalid points."""
    vals, runs = [], []
    for v in values:
        r = run_model(**{name: v})
        if r is not None:
            vals.append(v)
            runs.append(r)
    return np.array(vals), runs


for name, p in PARAMS.items():
    # ---- T_max vs parameter ------------------------------------------------
    fine_v, fine_r = sweep(name, np.linspace(p["lo"], p["hi"], 400))
    T_max_fine = np.array([r["T_max_C"] for r in fine_r])
    if len(fine_v) < len(np.linspace(p["lo"], p["hi"], 400)):
        print(f"{name}: no valid solution below {fine_v[0]:.3g}")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(fine_v, T_max_fine, color="#222222", lw=2)
    ax.axhline(T_FO_C, color="black", ls=":", lw=1.5, label=f"Flashover $T_{{FO}}$ = {T_FO_C:.0f} °C")
    ax.fill_between(fine_v, T_FO_C, np.maximum(T_max_fine, T_FO_C),
                    color=c_design, alpha=0.12, lw=0)
    ax.plot(p["design"], design_run["T_max_C"], "o", color=c_design, ms=8, zorder=5,
            label=f"Design: {p['sym']} = {p['design']:g}, $T_{{max}}$ = {design_run['T_max_C']:.0f} °C")
    ax.set_xlim(p["lo"], p["hi"])
    ax.set_ylim(0, max(min(T_max_fine.max() * 1.05, 2000), T_FO_C * 1.25))

    # where the curve crosses T_FO (only exists when flashover is possible in the range)
    above = T_max_fine >= T_FO_C
    if above.any() and not above.all():
        k = np.flatnonzero(above[:-1] != above[1:])[0]           # first sign change
        # refine the crossing exactly (root of T_max(param) - T_FO) inside the bracketing grid cell
        v_cross = brentq(lambda v: run_model(**{name: v})["T_max_C"] - T_FO_C,
                         fine_v[k], fine_v[k + 1], xtol=1e-10)
        ax.plot(v_cross, T_FO_C, "o", color="black", mec="white", ms=8, zorder=6)
        side = "below" if above[0] else "above"       # which side of the crossing is flashover
        report.append(f"{name:>4}: flashover (T_max >= {T_FO_C:.0f} C) when {name} is {side} "
                      f"{v_cross:.4g} {p['unit']}   (design {name} = {p['design']:g} {p['unit']}, "
                      f"T_max = {design_run['T_max_C']:.1f} C)")
        # show T_FO on the y-axis (drop the neighbouring tick so the labels don't collide)
        yt = [y for y in ax.get_yticks() if abs(y - T_FO_C) > 0.06 * ax.get_ylim()[1]]
        yt = sorted(yt + [T_FO_C])
        ax.set_yticks(yt)
        ax.set_yticklabels([f"{y:g}" for y in yt])
        ax.set_ylim(0, max(min(T_max_fine.max() * 1.05, 2000), T_FO_C * 1.25))  # set_yticks can resize
        for y, lab in zip(yt, ax.get_yticklabels()):
            if y == T_FO_C:
                lab.set_fontweight("bold")
    else:
        report.append(f"{name:>4}: no flashover for {name} in {fine_v[0]:.4g} to {p['hi']:g} "
                      f"{p['unit']} (highest T_max = {T_max_fine.max():.1f} C at "
                      f"{name} = {fine_v[T_max_fine.argmax()]:.4g}, below T_FO = {T_FO_C:.0f} C)")

    ax.set_xlabel(p["label"])
    ax.set_ylabel(r"$T_{max}$ (°C)")
    ax.set_title(f"Maximum smoke temperature vs {p['title']}")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(f"sensitivity_Tmax_{p['fname']}.png", dpi=300)

    # ---- family of T(t) curves ---------------------------------------------
    first_valid = fine_v[0]                      # curves only where the model is valid
    curve_vals = np.linspace(first_valid, p["hi"], N_CURVES)
    norm = mcolors.Normalize(first_valid, p["hi"])

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for v in curve_vals:
        r = run_model(**{name: v})
        if r is None:
            continue
        ax.plot(t_plot, T_s_of_t_C(t_plot, r["theta_inf"], r["tau"]),
                color=cmap_grey(norm(v)), lw=1.8)
    ax.plot(t_plot, T_s_of_t_C(t_plot, design_run["theta_inf"], design_run["tau"]),
            color=c_design, lw=3, zorder=4,
            label=f"Design ({p['sym']} = {p['design']:g})")
    ax.axhline(T_FO_C, color="black", ls=":", lw=1.5, label=f"Flashover $T_{{FO}}$ = {T_FO_C:.0f} °C")
    ax.axvline(t_b, color="gray", ls=":", lw=1)
    ax.set_xlim(0, t_end)
    ax.set_ylim(0, max(min(ax.get_ylim()[1], 1500), T_FO_C * 1.25))
    ax.set_xlabel("t (s)")
    ax.set_ylabel(r"$T_s$ (°C)")
    ax.set_title(f"Smoke layer temperature over time, varying {p['title']}")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="upper right")
    cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap_grey), ax=ax)
    cb.set_label(p["label"])
    fig.tight_layout()
    fig.savefig(f"sensitivity_curves_{p['fname']}.png", dpi=300)

print("\nFlashover thresholds (one parameter varied, others at design values):")
for line in report:
    print("  " + line)

plt.show()