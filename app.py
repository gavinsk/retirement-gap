"""
Retirement Gap Calculator – Streamlit (interactive)
Author: ChatGPT (for Gavin)

Quick start
-----------
1) Create a folder and save this file as `app.py`.
2) (Optional) Create a venv.
3) Install deps: `pip install streamlit numpy pandas matplotlib`.
4) Run: `streamlit run app.py`.

Notes
-----
- This app uses *real* (inflation-adjusted) math by default. Enter your spending in today's dollars.
- You can enter *nominal* return & inflation; the app converts to a real return internally.
- It computes the *required savings* to hit the target nest egg at retirement and shows the gap vs your current savings.
- Toggle Monte Carlo to add sequence risk; adjust volatility and see probability of success.

Planned enhancements
--------------------
- Tax buckets (pre-tax, Roth, taxable) and RMDs.
- Social Security claiming optimizer.
- Roth conversion windows.
"""

import math
from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import json
from datetime import datetime

# ----------------------------
# Utility functions
# ----------------------------

def ss_full_retirement_age_years(birth_year: int) -> float:
    """Return Social Security Full Retirement Age (years as float) based on birth year.
    Source SSA schedule: 1943-1954 -> 66; 1955: 66+2/12; ... ; 1959: 66+10/12; 1960+ -> 67.
    """
    if birth_year <= 1942:
        return 65.0
    if 1943 <= birth_year <= 1954:
        return 66.0
    if birth_year == 1955:
        return 66.0 + 2/12
    if birth_year == 1956:
        return 66.0 + 4/12
    if birth_year == 1957:
        return 66.0 + 6/12
    if birth_year == 1958:
        return 66.0 + 8/12
    if birth_year == 1959:
        return 66.0 + 10/12
    return 67.0  # 1960+

def present_value_of_schedule(cashflows: List[float], r: float) -> float:
    """PV of a series of real cashflows occurring at the start of each year.
    cashflows[0] happens at retirement (t=0)."""
    pv = 0.0
    for t, cf in enumerate(cashflows):
        pv += cf / ((1 + r) ** t)
    return pv

def nhrs_tier_c_pension_schedule(
    afc: float,
    service_years: float,
    retire_age: float,
    fra_age: float,
    years_in_retirement: int,
) -> List[float]:
    """Compute annual pension by year in retirement for NHRS Group I Tier C.
    Prior to FRA: AFC/60 * service; at/after FRA: AFC/66 * service."""
    pre = (afc / 60.0) * service_years
    post = (afc / 66.0) * service_years
    sched = []
    for y in range(years_in_retirement):
        age = retire_age + y
        sched.append(pre if age < fra_age else post)
    return sched

def nhrs_tier_c_pension_schedule_aligned(
    afc: float,
    service_years: float,
    spouse_retire_age: float,
    fra_age: float,
    user_retire_age: float,
    years_in_retirement: int,
) -> List[float]:
    """NHRS Tier C pension schedule for a spouse, aligned to the *user's* retirement timeline.
    Returns a list of length `years_in_retirement`, where each entry is the spouse pension
    paid that year (0 before spouse retirement). Pre-FRA uses AFC/60×service; post-FRA AFC/66×service.
    """
    pre = (afc / 60.0) * service_years
    post = (afc / 66.0) * service_years
    sched: List[float] = []
    for y in range(years_in_retirement):
        current_age_line = user_retire_age + y  # the 'age' marker along the user's retirement years
        if current_age_line < spouse_retire_age:
            sched.append(0.0)
            continue
        spouse_age_this_year = current_age_line
        sched.append(pre if spouse_age_this_year < fra_age else post)
    return sched

def nominal_to_real(nominal: float, inflation: float) -> float:
    """Convert nominal return to real using Fisher approximation.
    Inputs as decimals, e.g., 0.07 for 7%.
    """
    return (1 + nominal) / (1 + inflation) - 1


def annuity_pv(payment: float, r: float, n: int, grow: float = 0.0) -> float:
    """Present value of a (real) growing annuity with growth `grow` and discount `r`.
    If grow == 0, reduces to standard annuity PV.
    All rates are per period (annual) and real.
    """
    if n <= 0:
        return 0.0
    if abs(r - grow) < 1e-9:
        # near-equal rates: use limit form
        return payment * n / (1 + r)
    return payment * (1 - ((1 + grow) / (1 + r))**n) / (r - grow)


def annuity_fv(contrib: float, r: float, n: int, at_begin: bool = False) -> float:
    """Future value of level annual contributions `contrib` with real return `r` for `n` years.
    If at_begin is True, assumes contributions occur at period start (annuity due).
    """
    if n <= 0:
        return 0.0
    factor = ((1 + r)**n - 1) / r if r != 0 else n
    if at_begin:
        factor *= (1 + r)
    return contrib * factor


def required_nest_egg(target_real_spend: float, fixed_real_income: float, r_ret: float, years: int) -> float:
    """Calculate the nest egg needed at retirement to fund the net spending (after fixed income)
    for `years` with real discount rate `r_ret`.
    """
    net = max(target_real_spend - fixed_real_income, 0.0)
    return annuity_pv(net, r_ret, years, grow=0.0)


def fv_current_assets(current: float, r_accum: float, years: int) -> float:
    return current * ((1 + r_accum)**years)


def required_annual_savings(target_ne: float, fv_existing: float, r_accum: float, years: int, contrib_timing: str = "end") -> float:
    """Solve analytically for the level annual savings needed to reach a target nest egg.
    contrib_timing: 'end' for end-of-year, 'begin' for start-of-year contributions.
    """
    at_begin = (contrib_timing == "begin")
    # target_ne = fv_existing + FV(contribs)
    # S = (target_ne - fv_existing) / annuity_factor
    factor = annuity_fv(1.0, r_accum, years, at_begin=at_begin)  # FV of 1 per year
    if factor <= 0:
        return max(target_ne - fv_existing, 0.0)
    return max((target_ne - fv_existing) / factor, 0.0)


def simulate_path(years: int, start_balance: float, annual_save: float, r_mean: float, r_sigma: float, draw_series: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate balances during accumulation only, then during retirement with fixed real withdrawals.
    Returns balances array across all years and the per-year simulated returns.
    draw_series: an array of standard normal draws length `years`.
    """
    balances = np.zeros(years + 1)
    returns = r_mean + r_sigma * draw_series
    balances[0] = start_balance
    for t in range(years):
        balances[t] = max(balances[t], 0.0)
        balances[t] = balances[t] * (1 + returns[t]) + annual_save
        balances[t+1] = balances[t]
    return balances, returns


def simulate_retirement_drawdown(start_balance: float, years: int, real_withdrawal: float, r_mean: float, r_sigma: float, draw_series: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    balances = np.zeros(years + 1)
    returns = r_mean + r_sigma * draw_series
    balances[0] = start_balance
    for t in range(years):
        # withdraw at start of year (more conservative)
        bal_after_withdraw = balances[t] - real_withdrawal
        if bal_after_withdraw <= 0:
            balances[t+1] = 0.0
            continue
        balances[t+1] = bal_after_withdraw * (1 + returns[t])
    return balances, returns


def compute_afc_from_salary_path(current_salary_real: float, real_growth: float, years_to_retire: int, afc_years: int = 5) -> float:
    """Estimate AFC in *today's dollars* as the average of the last `afc_years` real salaries
    before retirement, given current salary (real) and expected *real* salary growth.
    If years_to_retire < afc_years, average the available years; if 0, return current.
    """
    if years_to_retire <= 0:
        return float(current_salary_real)
    start = max(0, years_to_retire - afc_years)
    # salaries in real terms (today's dollars)
    salaries = [current_salary_real * ((1 + real_growth) ** t) for t in range(start, years_to_retire)]
    return float(np.mean(salaries)) if salaries else float(current_salary_real)

# ----------------------------
# Streamlit UI
# ----------------------------

st.set_page_config(page_title="Retirement Gap Calculator", page_icon="💼", layout="wide")

st.title("💼 Retirement Gap Calculator")
st.caption("Interactive sliders to estimate the extra savings needed to retire on track. All amounts are real (today's dollars) unless noted.")

with st.sidebar:
    st.header("Assumptions")
    colA, colB = st.columns(2)
    with colA:
        age = st.number_input("Current age", min_value=18, max_value=80, value=38)
        retire_age = st.number_input("Target retirement age", min_value=40, max_value=80, value=60)
        life_exp = st.number_input("Plan to age", min_value=70, max_value=110, value=90)
    with colB:
        nominal_return = st.slider("Nominal return (avg)", 0.0, 0.15, 0.07, step=0.005)
        inflation = st.slider("Inflation", 0.0, 0.08, 0.025, step=0.0025)
        contrib_timing = st.selectbox("Contribution timing", ["end", "begin"], index=0)

    st.subheader("Assets & Savings")
    current_assets = st.number_input("Current investable assets ($)", min_value=0.0, value=350000.0, step=1000.0, format="%0.2f")
    current_annual_savings = st.number_input("Current annual savings ($)", min_value=0.0, value=24000.0, step=1000.0, format="%0.2f")

    st.subheader("Retirement Income & Spending")
    desired_spend = st.number_input("Desired annual spending in retirement (after-tax, today's $)", min_value=0.0, value=90000.0, step=1000.0, format="%0.2f")

    pension_mode = st.radio("Teacher pension input", ["Enter amount manually", "Compute with NHRS Tier C (AFC/60 then AFC/66 at FRA)"], index=0)
    birth_year_default = int(datetime.utcnow().year - age)
    if pension_mode.startswith("Compute"):
        colp1, colp2, colp3 = st.columns(3)
        with colp1:
            service_years = st.number_input("Creditable service at retirement (years)", min_value=0.0, value=30.0, step=0.5)
        with colp2:
            birth_year = st.number_input("Birth year", min_value=1940, max_value=2010, value=birth_year_default)
        with colp3:
            afc_method = st.radio("AFC method", ["Enter AFC directly", "Estimate from salary growth"], index=1)
        ss_fra_age = ss_full_retirement_age_years(int(birth_year))
        st.caption(f"FRA (based on birth year): ~{ss_fra_age:.2f} years")

        if afc_method.startswith("Enter"):
            afc_val = st.number_input("AFC (avg of 5 highest years, today's $)", min_value=0.0, value=80000.0, step=1000.0, format="%0.2f")
            pension_inputs = {"mode": "NHRS_TierC", "afc_method": "manual_afc", "afc": afc_val, "service_years": service_years, "birth_year": int(birth_year), "fra_age": ss_fra_age}
        else:
            sc1, sc2 = st.columns(2)
            with sc1:
                salary_current = st.number_input("Current salary (today's $)", min_value=0.0, value=80000.0, step=1000.0, format="%0.2f")
            with sc2:
                salary_growth_real = st.slider("Real salary growth (above inflation)", 0.0, 0.04, 0.01, step=0.0025)
            pension_inputs = {"mode": "NHRS_TierC", "afc_method": "estimate", "salary_current": salary_current, "salary_growth_real": salary_growth_real, "service_years": service_years, "birth_year": int(birth_year), "fra_age": ss_fra_age}
        pension_manual_amount = None
    else:
        pension_manual_amount = st.number_input("Teacher pension (annual, today's $)", min_value=0.0, value=28000.0, step=1000.0, format="%0.2f")
        pension_inputs = {"mode": "manual"}

    social_security = st.number_input("Social Security (annual at claiming age, today's $)", min_value=0.0, value=32000.0, step=1000.0, format="%0.2f")
    ss_start_age = st.number_input("Social Security start age", min_value=60.0, max_value=70.0, value=67.0, step=0.5, help="Use your planned claiming age; default 67")

st.subheader("Spouse/Partner (optional)")
add_spouse = st.checkbox("Add spouse/partner NHRS & Social Security", value=False)
if add_spouse:
    sp_col1, sp_col2 = st.columns(2)
    with sp_col1:
        spouse_retire_age = st.number_input("Spouse target retirement age", min_value=40.0, max_value=80.0, value=float(retire_age), step=0.5)
        spouse_birth_year = st.number_input("Spouse birth year", min_value=1940, max_value=2010, value=birth_year_default)
        spouse_ss_annual = st.number_input("Spouse Social Security (annual at claiming age, today's $)", min_value=0.0, value=0.0, step=1000.0, format="%0.2f")
        spouse_ss_start_age = st.number_input("Spouse SS start age", min_value=60.0, max_value=70.0, value=67.0, step=0.5)
    with sp_col2:
        spouse_pension_mode = st.radio("Spouse teacher pension input", ["Enter amount manually", "Compute with NHRS Tier C"], index=0)
        if spouse_pension_mode.startswith("Compute"):
            sp2a, sp2b, sp2c = st.columns(3)
            with sp2a:
                spouse_service_years = st.number_input("Spouse creditable service (years)", min_value=0.0, value=25.0, step=0.5)
            with sp2b:
                spouse_afc_method = st.radio("AFC method (spouse)", ["Enter AFC directly", "Estimate from salary growth"], index=1)
            with sp2c:
                pass
            spouse_fra_age = ss_full_retirement_age_years(int(spouse_birth_year))
            st.caption(f"Spouse FRA: ~{spouse_fra_age:.2f} years")
            if spouse_afc_method.startswith("Enter"):
                spouse_afc_val = st.number_input("Spouse AFC (today's $)", min_value=0.0, value=80000.0, step=1000.0, format="%0.2f")
                spouse_inputs = {
                    "active": True,
                    "mode": "NHRS_TierC",
                    "afc_method": "manual_afc",
                    "afc": spouse_afc_val,
                    "service_years": spouse_service_years,
                    "retire_age": float(spouse_retire_age),
                    "birth_year": int(spouse_birth_year),
                    "fra_age": spouse_fra_age,
                }
            else:
                sp3a, sp3b = st.columns(2)
                with sp3a:
                    spouse_salary_current = st.number_input("Spouse current salary (today's $)", min_value=0.0, value=80000.0, step=1000.0, format="%0.2f")
                with sp3b:
                    spouse_salary_growth_real = st.slider("Spouse real salary growth", 0.0, 0.04, 0.01, step=0.0025)
                spouse_inputs = {
                    "active": True,
                    "mode": "NHRS_TierC",
                    "afc_method": "estimate",
                    "salary_current": spouse_salary_current,
                    "salary_growth_real": spouse_salary_growth_real,
                    "service_years": spouse_service_years,
                    "retire_age": float(spouse_retire_age),
                    "birth_year": int(spouse_birth_year),
                    "fra_age": spouse_fra_age,
                }
        else:
            spouse_pension_manual = st.number_input("Spouse teacher pension (annual, today's $)", min_value=0.0, value=0.0, step=1000.0, format="%0.2f")
            spouse_inputs = {"active": True, "mode": "manual", "manual_amount": spouse_pension_manual, "retire_age": float(spouse_retire_age)}
else:
    spouse_inputs = {"active": False}

# Monte Carlo (optional)
st.subheader("Monte Carlo (optional)")
mc_on = st.checkbox("Enable Monte Carlo (sequence risk)", value=False)
r_sigma = st.slider("Return volatility (σ, real)", 0.0, 0.25, 0.12, step=0.005)
n_sims = st.slider("Simulations", 100, 5000, 1000, step=100)

# Survivor modeling (optional)
st.subheader("Survivor modeling (optional)")
survivor_on = st.checkbox("Model a survivor scenario (NHRS options)", value=False, help="Apply Option 2/3/4-style reductions and survivor continuance. Uses your inputs below; factors vary by age and NHRS; enter your estimate from NHRS.")
if survivor_on:
    who_first = st.selectbox("Who dies first?", ["You", "Spouse"], index=0)
    first_death_age = st.number_input("First-death age (of that person)", min_value=55.0, max_value=110.0, value=85.0, step=0.5)
    with st.expander("Your pension – survivor option"):
        your_surv_choice = st.selectbox("Survivor %", ["None (0%)", "50%", "100%", "Custom"], index=2)
        if your_surv_choice == "50%":
            your_surv_pct = 0.50
        elif your_surv_choice == "100%":
            your_surv_pct = 1.00
        elif your_surv_choice == "None (0%)":
            your_surv_pct = 0.0
        else:
            your_surv_pct = st.slider("Custom survivor %", 0.0, 1.0, 1.0, step=0.05)
        your_reduction_pct = st.slider("Joint-life reduction vs Maximum (%)", 0.0, 0.30, 0.12, step=0.005, help="Enter your NHRS-estimated reduction for the survivorship option you’d choose.")
        your_popup = st.checkbox("Pop-up to Maximum if beneficiary dies first? (Option 4A/4B)", value=True)
    with st.expander("Spouse pension – survivor option"):
        spouse_surv_choice = st.selectbox("Spouse survivor %", ["None (0%)", "50%", "100%", "Custom"], index=2)
        if spouse_surv_choice == "50%":
            spouse_surv_pct = 0.50
        elif spouse_surv_choice == "100%":
            spouse_surv_pct = 1.00
        elif spouse_surv_choice == "None (0%)":
            spouse_surv_pct = 0.0
        else:
            spouse_surv_pct = st.slider("Spouse custom survivor %", 0.0, 1.0, 1.0, step=0.05)
        spouse_reduction_pct = st.slider("Spouse joint-life reduction vs Maximum (%)", 0.0, 0.30, 0.12, step=0.005)
        spouse_popup = st.checkbox("Spouse pop-up if beneficiary dies first?", value=True)
else:
    who_first, first_death_age = None, None
    your_surv_pct = spouse_surv_pct = 0.0
    your_reduction_pct = spouse_reduction_pct = 0.0
    your_popup = spouse_popup = False

# Taxes & Insurance (netting)
with st.sidebar:
    st.subheader("Taxes & insurance (netting)")
    apply_netting = st.checkbox("Show NET after taxes & insurance", value=True)
    col_tax = st.columns(2)
    with col_tax[0]:
        eff_tax_pension = st.slider("Eff. tax on pensions", 0.0, 0.35, 0.12, step=0.01, help="Approx. combined federal+state effective rate on pension income")
    with col_tax[1]:
        eff_tax_ss = st.slider("Eff. tax on Social Security", 0.0, 0.25, 0.05, step=0.01, help="Effective rate after 0–85% of SS is taxable; this is a planning simplification")
    col_med = st.columns(3)
    with col_med[0]:
        medicare_age = st.number_input("Medicare age", min_value=60.0, max_value=70.0, value=65.0, step=0.5)
    with col_med[1]:
        medicare_prem_annual = st.number_input("Medicare+supp per person (annual)", min_value=0.0, value=3000.0, step=100.0, format="%0.2f")
    with col_med[2]:
        pre65_prem_annual = st.number_input("Pre-65 health per person (annual)", min_value=0.0, value=6000.0, step=100.0, format="%0.2f")

# Derived values
years_to_retire = max(int(retire_age - age), 0)
years_in_retirement = max(int(life_exp - retire_age), 0)
real_return_accum = nominal_to_real(nominal_return, inflation)
real_return_ret = real_return_accum  # same assumption; can split later

# Build fixed-income schedule by retirement year
if pension_inputs["mode"] == "NHRS_TierC":
    fra_age = pension_inputs["fra_age"]
    # Determine AFC to use at retirement (today's $) – either direct entry or estimated from salary growth
    if pension_inputs.get("afc_method") == "estimate":
        afc_used = compute_afc_from_salary_path(
            current_salary_real=float(pension_inputs["salary_current"]),
            real_growth=float(pension_inputs["salary_growth_real"]),
            years_to_retire=years_to_retire,
            afc_years=5,
        )
    else:
        afc_used = float(pension_inputs["afc"])  # manual AFC

    pension_by_year = nhrs_tier_c_pension_schedule(
        afc=afc_used,
        service_years=float(pension_inputs["service_years"]),
        retire_age=float(retire_age),
        fra_age=float(fra_age),
        years_in_retirement=years_in_retirement,
    )
    pension_pre = (afc_used / 60.0) * float(pension_inputs["service_years"])
    pension_post = (afc_used / 66.0) * float(pension_inputs["service_years"])
else:
    pension_by_year = [pension_manual_amount] * years_in_retirement
    pension_pre = pension_manual_amount
    pension_post = pension_manual_amount
    afc_used = None

# My Social Security schedule aligned to my retirement
ss_by_year = []
for y in range(years_in_retirement):
    age_y = retire_age + y
    ss_by_year.append(social_security if age_y >= ss_start_age else 0.0)

# My fixed income schedule
my_fixed_income_schedule = [ (pension_by_year[y] + ss_by_year[y]) for y in range(years_in_retirement) ]

# Spouse schedules (optional)
spouse_pension_by_year = [0.0] * years_in_retirement
spouse_ss_by_year = [0.0] * years_in_retirement
if spouse_inputs.get("active"):
    if spouse_inputs["mode"] == "NHRS_TierC":
        # Determine spouse AFC
        if spouse_inputs.get("afc_method") == "estimate":
            sp_afc_used = compute_afc_from_salary_path(
                current_salary_real=float(spouse_inputs["salary_current"]),
                real_growth=float(spouse_inputs["salary_growth_real"]),
                years_to_retire=max(int(spouse_inputs["retire_age"] - retire_age + years_to_retire), 0),
                afc_years=5,
            )
        else:
            sp_afc_used = float(spouse_inputs["afc"])  # manual AFC
        spouse_pension_by_year = nhrs_tier_c_pension_schedule_aligned(
            afc=sp_afc_used,
            service_years=float(spouse_inputs["service_years"]),
            spouse_retire_age=float(spouse_inputs["retire_age"]),
            fra_age=float(spouse_inputs["fra_age"]),
            user_retire_age=float(retire_age),
            years_in_retirement=years_in_retirement,
        )
    else:
        # Manual flat pension starting at spouse retire age
        sp_amt = float(spouse_inputs.get("manual_amount", 0.0))
        spouse_pension_by_year = [ sp_amt if (retire_age + y) >= float(spouse_inputs["retire_age"]) else 0.0 for y in range(years_in_retirement) ]

    # Spouse SS schedule
    for y in range(years_in_retirement):
        current_age_line = retire_age + y
        spouse_ss_by_year[y] = spouse_ss_annual if current_age_line >= float(spouse_ss_start_age) else 0.0

# Household fixed income combines both (base, both alive assumptions)
fixed_income_schedule_base = [ my_fixed_income_schedule[y] + spouse_pension_by_year[y] + spouse_ss_by_year[y] for y in range(years_in_retirement) ]

# Apply survivor modeling if enabled
if survivor_on and years_in_retirement > 0:
    # Determine index of first death on user's timeline
    death_idx = int(round(max(first_death_age - retire_age, 0))) if first_death_age is not None else years_in_retirement
    death_idx = min(max(death_idx, 0), years_in_retirement)

    # Your pension: base and reduced (joint-life)
    your_base = pension_by_year
    your_joint = [amt * (1 - your_reduction_pct) for amt in your_base]

    # Spouse pension: base and reduced (joint-life)
    spouse_base = spouse_pension_by_year
    spouse_joint = [amt * (1 - spouse_reduction_pct) for amt in spouse_base]

    # Pre-death: both alive
    pre_pension_you = [your_joint[y] for y in range(years_in_retirement)]
    pre_pension_sp = [spouse_joint[y] for y in range(years_in_retirement)]

    # Post-death adjustments
    adj_you = pre_pension_you.copy()
    adj_sp = pre_pension_sp.copy()

    if who_first == "You":
        for y in range(death_idx, years_in_retirement):
            # You died -> your pension to survivor at survivor % of your joint amount
            adj_you[y] = your_joint[y] * your_surv_pct
            # Spouse alive; if spouse opted pop-up, their pension reverts to base; else remains joint
            adj_sp[y] = spouse_base[y] if spouse_popup else spouse_joint[y]
    elif who_first == "Spouse":
        for y in range(death_idx, years_in_retirement):
            # Spouse died -> spouse pension to your survivor % of spouse joint amount
            adj_sp[y] = spouse_joint[y] * spouse_surv_pct
            # You alive; if you opted pop-up, your pension reverts to base; else remains joint
            adj_you[y] = your_base[y] if your_popup else your_joint[y]

    # Social Security: before death, both; after death, only the larger check remains
    ss_combined = []
    for y in range(years_in_retirement):
        if y < death_idx:
            ss_combined.append(ss_by_year[y] + spouse_ss_by_year[y])
        else:
            ss_combined.append(max(ss_by_year[y], spouse_ss_by_year[y]))

    # Component schedules after survivor modeling
    combined_pension_schedule = [adj_you[y] + adj_sp[y] for y in range(years_in_retirement)]
    combined_ss_schedule = ss_combined
    fixed_income_schedule = [combined_pension_schedule[y] + combined_ss_schedule[y] for y in range(years_in_retirement)]
else:
    # No survivor modeling: components are straightforward sums
    combined_pension_schedule = [pension_by_year[y] + spouse_pension_by_year[y] for y in range(years_in_retirement)]
    combined_ss_schedule = [ss_by_year[y] + spouse_ss_by_year[y] for y in range(years_in_retirement)]
    fixed_income_schedule = [combined_pension_schedule[y] + combined_ss_schedule[y] for y in range(years_in_retirement)]

# Build healthcare/insurance cost schedule (household)
now_year = datetime.utcnow().year
user_birth_year = now_year - int(age)
health_costs_schedule = [0.0] * years_in_retirement
for y in range(years_in_retirement):
    # User age in each retirement year is retire_age + y
    user_age_y = retire_age + y
    # Spouse age based on calendar year if spouse info present
    cal_year = now_year + years_to_retire + y
    spouse_age_y = (cal_year - int(spouse_inputs.get("birth_year", user_birth_year))) if spouse_inputs.get("active") else None
    # Add user premiums
    if apply_netting:
        health_costs_schedule[y] += pre65_prem_annual if user_age_y < medicare_age else medicare_prem_annual
        # Add spouse premiums if applicable
        if spouse_inputs.get("active") and spouse_age_y is not None:
            health_costs_schedule[y] += pre65_prem_annual if spouse_age_y < medicare_age else medicare_prem_annual

# Apply effective taxes to component schedules
if apply_netting:
    net_fixed_income_before_ins = [
        (combined_pension_schedule[y] * (1 - eff_tax_pension)) + (combined_ss_schedule[y] * (1 - eff_tax_ss))
        for y in range(years_in_retirement)
    ]
    net_fixed_income_schedule = [ net_fixed_income_before_ins[y] - health_costs_schedule[y] for y in range(years_in_retirement) ]
else:
    net_fixed_income_schedule = fixed_income_schedule

# Target nest egg needed at retirement using NET schedule of spending
net_spend_schedule = [ max(desired_spend - net_fixed_income_schedule[y], 0.0) for y in range(years_in_retirement) ]
needed_at_retire = present_value_of_schedule(net_spend_schedule, real_return_ret)


# Future value of current assets
fv_existing = fv_current_assets(current_assets, real_return_accum, years_to_retire)

# Required total annual savings to hit target
req_total_savings = required_annual_savings(
    target_ne=needed_at_retire,
    fv_existing=fv_existing,
    r_accum=real_return_accum,
    years=years_to_retire,
    contrib_timing=contrib_timing,
)

extra_needed = max(req_total_savings - current_annual_savings, 0.0)

# Deterministic balances timeline (assumes you contribute req_total_savings)
years = list(range(years_to_retire + 1))
balances_det = [current_assets]
for t in range(years_to_retire):
    bal = balances_det[-1] * (1 + real_return_accum) + req_total_savings
    balances_det.append(bal)

# ----------------------------
# Layout
# ----------------------------

m1, m2, m3, m4 = st.columns(4)
with m1:
    st.metric("Years to retirement", years_to_retire)
with m2:
    st.metric("Years in retirement", years_in_retirement)
with m3:
    st.metric("Nest egg needed at retirement", f"${needed_at_retire:,.0f}")
with m4:
    st.metric("FV of current assets at retirement", f"${fv_existing:,.0f}")

c1, c2, c3 = st.columns(3)
with c1:
    st.metric("Required total annual savings", f"${req_total_savings:,.0f}")
with c2:
    st.metric("Your current annual savings", f"${current_annual_savings:,.0f}")
with c3:
    st.metric("Extra needed per year", f"${extra_needed:,.0f}")

st.divider()

# Graph + table stacked
st.subheader("Projected balance at retirement (deterministic)")
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(years, balances_det, linewidth=2)
ax.set_xlabel("Years from now")
ax.set_ylabel("Balance ($, real)")
ax.grid(True, alpha=0.3)
st.pyplot(fig)

st.subheader("Household fixed income snapshots (real)")
if years_in_retirement > 0:
    first_year_fi_gross = fixed_income_schedule[0]
    steady_state_fi_gross = max(fixed_income_schedule)
    first_year_fi_net = net_fixed_income_schedule[0]
    steady_state_fi_net = max(net_fixed_income_schedule)
else:
    first_year_fi_gross = steady_state_fi_gross = first_year_fi_net = steady_state_fi_net = 0.0

df_snap = pd.DataFrame(
    {
        "Scenario": ["Year 1 of retirement", "Maximum fixed-income year"],
        "Gross household fixed income ($)": [first_year_fi_gross, steady_state_fi_gross],
        "Net after tax & insurance ($)": [first_year_fi_net, steady_state_fi_net],
        "Net to fund from portfolio ($)": [max(desired_spend - first_year_fi_net, 0.0), max(desired_spend - steady_state_fi_net, 0.0)],
    }
)
st.write(df_snap.style.format({
    "Gross household fixed income ($)": "${:,.0f}",
    "Net after tax & insurance ($)": "${:,.0f}",
    "Net to fund from portfolio ($)": "${:,.0f}",
}))

st.divider()

if mc_on and years_to_retire + years_in_retirement > 0:
    st.subheader("Monte Carlo (accumulation + retirement drawdown)")

    rng = np.random.default_rng(42)
    success = 0
    terminal_balances = []

    # Helper: simulate drawdown with schedule of withdrawals
    def simulate_drawdown_with_schedule(start_balance: float, withdrawals: List[float], r_mean: float, r_sigma: float) -> float:
        bal = start_balance
        draws = rng.standard_normal(len(withdrawals))
        rets = r_mean + r_sigma * draws
        for t, w in enumerate(withdrawals):
            bal = bal - w
            if bal <= 0:
                return 0.0
            bal = bal * (1 + rets[t])
        return bal

    for _ in range(n_sims):
        # Accumulation phase (using required total savings)
        draws_accum = rng.standard_normal(years_to_retire)
        bal = current_assets
        for t in range(years_to_retire):
            bal = bal * (1 + (real_return_accum + r_sigma * draws_accum[t])) + req_total_savings

        # Retirement phase withdrawals are the net spending schedule
        terminal = simulate_drawdown_with_schedule(bal, net_spend_schedule, real_return_ret, r_sigma)
        terminal_balances.append(terminal)
        if terminal > 0:
            success += 1

    success_rate = success / n_sims * 100

    colL, colR = st.columns([1, 1])
    with colL:
        st.metric("Monte Carlo success rate", f"{success_rate:0.1f}%")
    with colR:
        st.metric("Median terminal balance", f"${np.median(terminal_balances):,.0f}")

    fig2, ax2 = plt.subplots(figsize=(7, 4))
    ax2.hist(terminal_balances, bins=30)
    ax2.set_xlabel("Terminal balance ($, real)")
    ax2.set_ylabel("Frequency")
    st.pyplot(fig2)

st.info(
    """
**Interpretation tips**
- The pension shown uses **NHRS Tier C** rules if selected: prior to your full Social Security retirement age (FRA) it uses AFC/60×service, then recalculates to AFC/66×service starting the month after FRA. Social Security starts at your selected age.
- The *required total annual savings* is what you need to save each year until retirement to fund your target lifestyle given these piecewise cash flows.
- *Extra needed per year* is the difference between that and what you're currently saving.
- Use the Monte Carlo to stress-test sequence risk. If success rate is <85–90%, consider higher savings, lower spending, or later retirement.
    """
)

# ----------------------------
# Export for ChatGPT analysis
# ----------------------------

st.divider()
st.subheader("Export for ChatGPT analysis")

# Summaries for MC (if run)
mc_summary = None
if mc_on:
    q10 = float(np.percentile(terminal_balances, 10)) if len(terminal_balances) else None
    q50 = float(np.percentile(terminal_balances, 50)) if len(terminal_balances) else None
    q90 = float(np.percentile(terminal_balances, 90)) if len(terminal_balances) else None
    mc_summary = {
        "enabled": True,
        "simulations": int(n_sims),
        "volatility_sigma_real": float(r_sigma),
        "success_rate_pct": float(success_rate),
        "terminal_balance_quantiles": {"p10": q10, "p50": q50, "p90": q90},
    }
else:
    mc_summary = {"enabled": False}

# Deterministic timeline DataFrame
ages = [int(age) + t for t in years]
df_timeline = pd.DataFrame({
    "year_from_now": years,
    "age": ages,
    "balance_real": balances_det,
})

# Build JSON payload
export_payload = {
    "tool": "Retirement Gap Calculator (Streamlit)",
    "version": "v1.1-NHRS",
    "exported_at_iso": datetime.utcnow().isoformat() + "Z",
    "units": {"currency": "USD_real", "rates": "annual"},
    "inputs": {
        "age_current": int(age),
        "age_retire": int(retire_age),
        "age_plan_to": int(life_exp),
        "returns": {
            "nominal_mean": float(nominal_return),
            "inflation": float(inflation),
            "real_mean": float(real_return_accum),
        },
        "assets_current": float(current_assets),
        "savings_current_annual": float(current_annual_savings),
        "contribution_timing": contrib_timing,
        "spending_target_after_tax": float(desired_spend),
        "pension": pension_inputs | {"manual_amount": float(pension_manual_amount or 0.0)},
        "social_security": {"annual": float(social_security), "start_age": float(ss_start_age)},
        "spouse": spouse_inputs | {"ss_annual": float(locals().get('spouse_ss_annual', 0.0)), "ss_start_age": float(locals().get('spouse_ss_start_age', 67.0))},
    },
    "derived": {
        "years_to_retire": int(years_to_retire),
        "years_in_retirement": int(years_in_retirement),
        "nest_egg_needed_at_retirement": float(needed_at_retire),
        "fv_existing_assets_at_retirement": float(fv_existing),
        "required_total_annual_savings": float(req_total_savings),
        "extra_needed_annual": float(extra_needed),
        "pension_afc_used": (float(afc_used) if afc_used is not None else None),
    },
    "schedules": {
        "fixed_income_gross": fixed_income_schedule,
        "fixed_income_net": net_fixed_income_schedule,
        "combined_pension": combined_pension_schedule,
        "combined_social_security": combined_ss_schedule,
        "health_costs_schedule": health_costs_schedule,
        "pension_by_year": pension_by_year,
        "social_security_by_year": ss_by_year,
        "spouse_pension_by_year": spouse_pension_by_year,
        "spouse_social_security_by_year": spouse_ss_by_year,
        "net_spend_schedule": net_spend_schedule,
    },
    "deterministic_timeline": df_timeline.to_dict(orient="list"),
    "monte_carlo": mc_summary,
}

# Enrich export with survivor settings
export_payload["survivor"] = {
    "enabled": bool(survivor_on),
    "who_first": who_first,
    "first_death_age": float(first_death_age) if survivor_on else None,
    "your": {"survivor_pct": float(your_surv_pct), "reduction_pct": float(your_reduction_pct), "pop_up": bool(your_popup)},
    "spouse": {"survivor_pct": float(spouse_surv_pct), "reduction_pct": float(spouse_reduction_pct), "pop_up": bool(spouse_popup)},
}

# Netting settings
export_payload["netting"] = {
    "apply_netting": bool(apply_netting),
    "eff_tax_pension": float(eff_tax_pension),
    "eff_tax_social_security": float(eff_tax_ss),
    "medicare_age": float(medicare_age),
    "medicare_premium_annual_per_person": float(medicare_prem_annual),
    "pre65_premium_annual_per_person": float(pre65_prem_annual),
}

# Download buttons
st.download_button(
    label="Download JSON (for ChatGPT)",
    data=json.dumps(export_payload, indent=2),
    file_name="retirement_export.json",
    mime="application/json",
)

csv_data = df_timeline.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download timeline CSV",
    data=csv_data,
    file_name="retirement_timeline.csv",
    mime="text/csv",
)

md = f"""
# Retirement Summary (for ChatGPT)
- Export time (UTC): {export_payload['exported_at_iso']}
- Years to retire: {years_to_retire}
- Years in retirement: {years_in_retirement}
- Nest egg needed at retirement: ${needed_at_retire:,.0f}
- FV of current assets at retirement: ${fv_existing:,.0f}
- Required total annual savings: ${req_total_savings:,.0f}
- Current annual savings: ${current_annual_savings:,.0f}
- Extra needed per year: ${extra_needed:,.0f}
- Monte Carlo enabled: {mc_summary.get('enabled')}
- Pension mode: {pension_inputs.get('mode')}
- Pension pre-FRA (if NHRS): ${pension_pre:,.0f}
- Pension post-FRA (if NHRS): ${pension_post:,.0f}
- AFC used (today's $): {afc_used if afc_used is None else f'${afc_used:,.0f}'}
- Spouse included: {spouse_inputs.get('active')}
- First-year household fixed income (gross): ${ (fixed_income_schedule[0] if years_in_retirement>0 else 0):,.0f}
- First-year household fixed income (net): ${ (net_fixed_income_schedule[0] if years_in_retirement>0 else 0):,.0f}
- Max household fixed income (gross): ${ (max(fixed_income_schedule) if years_in_retirement>0 else 0):,.0f}
- Max household fixed income (net): ${ (max(net_fixed_income_schedule) if years_in_retirement>0 else 0):,.0f}
- Survivor modeling: {survivor_on}
- First-death: {who_first if survivor_on else '—'} at age {first_death_age if survivor_on else '—'}
"""

st.download_button(
    label="Download Markdown summary",
    data=md,
    file_name="retirement_summary.md",
    mime="text/markdown",
)
