"""Pure purchase/hold/sell economics for a Singapore private residential unit.

Rates reflect rules in force for purchases from 4 Jul 2025 (SSD) and 27 Apr 2023 (ABSD).
Check IRAS before relying on them: governments change these often.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from enum import Enum

import numpy as np

class Residency(str, Enum):
    SC = "Singapore Citizen"
    PR = "Permanent Resident"
    FOREIGNER = "Foreigner"


# ABSD rate for the 1st, 2nd and 3rd-or-later residential property.
ABSD_RATES: dict[Residency, tuple[float, float, float]] = {
    Residency.SC: (0.0, 0.20, 0.30),
    Residency.PR: (0.05, 0.30, 0.35),
    Residency.FOREIGNER: (0.60, 0.60, 0.60),
}

# Buyer's Stamp Duty: (band width, marginal rate).
BSD_BANDS: tuple[tuple[float, float], ...] = (
    (180_000, 0.01),
    (180_000, 0.02),
    (640_000, 0.03),
    (500_000, 0.04),
    (1_500_000, 0.05),
    (math.inf, 0.06),
)

# Seller's Stamp Duty: (held up to N years, rate on sale price).
SSD_SCHEDULE: tuple[tuple[float, float], ...] = ((1, 0.16), (2, 0.12), (3, 0.08), (4, 0.04))


def bsd(price: float) -> float:
    duty, remaining = 0.0, price
    for width, rate in BSD_BANDS:
        portion = min(remaining, width)
        duty += portion * rate
        remaining -= portion
        if remaining <= 0:
            break
    return duty


def absd_rate(residency: Residency, nth_property: int) -> float:
    return ABSD_RATES[residency][min(max(nth_property, 1), 3) - 1]


def ssd_rate(holding_years: float) -> float:
    for limit, rate in SSD_SCHEDULE:
        if holding_years <= limit:
            return rate
    return 0.0


# MAS maximum loan-to-value for individual borrowers with bank loans, by number of
# housing loans (1st, 2nd, 3rd or later). The second row applies when the loan
# tenure exceeds 30 years or borrower age + tenure exceeds 65.
LTV_STANDARD: tuple[float, float, float] = (0.75, 0.45, 0.35)
LTV_REDUCED: tuple[float, float, float] = (0.55, 0.25, 0.15)
MAX_STANDARD_TENURE = 30
MAX_AGE_PLUS_TENURE = 65
# Minimum cash downpayment (share of price) for the 1st, 2nd and 3rd+ housing loan.
MIN_CASH_STANDARD: tuple[float, float, float] = (0.05, 0.25, 0.25)
MIN_CASH_REDUCED: tuple[float, float, float] = (0.10, 0.25, 0.25)


@dataclass(frozen=True)
class LtvCap:
    ltv: float
    min_cash_rate: float  # minimum share of the price paid in cash (not CPF)
    reason: str


def ltv_cap(housing_loans: int, tenure_years: int, borrower_age: int) -> LtvCap:
    """Maximum LTV and minimum cash downpayment, with the rule that set them."""
    tier = min(max(housing_loans, 1), 3) - 1
    ordinal = ("first", "second", "third or later")[tier]
    long_tenure = tenure_years > MAX_STANDARD_TENURE
    old = borrower_age + tenure_years > MAX_AGE_PLUS_TENURE
    reduced = long_tenure or old
    ltv = (LTV_REDUCED if reduced else LTV_STANDARD)[tier]
    reason = f"{ordinal} housing loan"
    if long_tenure:
        reason += f", tenure over {MAX_STANDARD_TENURE} years"
    if old:
        reason += f", age {borrower_age} + tenure {tenure_years} exceeds {MAX_AGE_PLUS_TENURE}"
    min_cash = (MIN_CASH_REDUCED if reduced else MIN_CASH_STANDARD)[tier]
    return LtvCap(ltv=ltv, min_cash_rate=min_cash, reason=reason)


def monthly_installment(principal: float, annual_rate: float, years: int) -> float:
    n = years * 12
    if principal <= 0:
        return 0.0
    r = annual_rate / 12
    if r == 0:
        return principal / n
    return principal * r / (1 - (1 + r) ** -n)


def outstanding_balance(principal: float, annual_rate: float, years: int, months_paid: int) -> float:
    if principal <= 0:
        return 0.0
    months_paid = min(months_paid, years * 12)
    r = annual_rate / 12
    pmt = monthly_installment(principal, annual_rate, years)
    if r == 0:
        return principal - pmt * months_paid
    growth = (1 + r) ** months_paid
    return principal * growth - pmt * (growth - 1) / r


@dataclass(frozen=True)
class Purchase:
    price: float
    downpayment: float
    annual_interest_rate: float  # 0.03 == 3%
    holding_years: float
    loan_tenure_years: int = 30
    residency: Residency = Residency.SC
    nth_property: int = 1  # also taken as the number of housing loans for the LTV cap
    borrower_age: int = 35
    monthly_rent: float = 0.0
    monthly_maintenance: float = 0.0
    annual_property_tax: float = 0.0
    buying_legal_fees: float = 3_000.0
    selling_cost_rate: float = 0.02  # agent commission + legal, as share of sale price

    def __post_init__(self) -> None:
        if self.price <= 0:
            raise ValueError("price must be positive")
        if not 0 <= self.downpayment <= self.price:
            raise ValueError("downpayment must be between 0 and the price")
        if self.holding_years <= 0:
            raise ValueError("holding period must be positive")
        if self.loan_tenure_years <= 0:
            raise ValueError("loan tenure must be positive")
        if self.borrower_age <= 0:
            raise ValueError("borrower age must be positive")

    @property
    def loan(self) -> float:
        return self.price - self.downpayment

    @property
    def months(self) -> int:
        return max(1, round(self.holding_years * 12))

    @property
    def ltv_limit(self) -> LtvCap:
        return ltv_cap(self.nth_property, self.loan_tenure_years, self.borrower_age)

    @property
    def min_downpayment(self) -> float:
        """Smallest total downpayment the cap allows."""
        return self.price * (1 - self.ltv_limit.ltv)

    @property
    def min_cash_downpayment(self) -> float:
        return self.price * self.ltv_limit.min_cash_rate

    @property
    def ltv_exceeded(self) -> bool:
        return self.loan > self.price * self.ltv_limit.ltv + 1e-6


@dataclass(frozen=True)
class Outcome:
    sale_price: float
    downpayment: float
    bsd: float
    absd: float
    buying_legal_fees: float
    upfront_cash: float
    monthly_installment: float
    interest_paid: float
    principal_repaid: float
    outstanding_loan: float
    holding_costs: float
    rental_income: float
    ssd: float
    selling_costs: float
    net_profit: float
    cash_invested: float  # upfront + instalments + holding costs - rent, never below upfront
    roi: float  # net profit / cash_invested
    cash_flows: tuple[float, ...]  # month 0 .. month N, investor's perspective

    def line_items(self) -> tuple[tuple[str, float], ...]:
        """Signed cash movements from the investor's side, in time order. They sum to net_profit."""
        return (
            ("Downpayment", -self.downpayment),
            ("Buyer's stamp duty", -self.bsd),
            ("Additional buyer's stamp duty", -self.absd),
            ("Legal fees (buying)", -self.buying_legal_fees),
            ("Instalments paid (interest + principal)", -(self.interest_paid + self.principal_repaid)),
            ("Maintenance + property tax", -self.holding_costs),
            ("Rent received", self.rental_income),
            ("Sale price", self.sale_price),
            ("Loan repaid at sale", -self.outstanding_loan),
            ("Seller's stamp duty", -self.ssd),
            ("Selling costs", -self.selling_costs),
        )

    @cached_property
    def annualized_return(self) -> float:
        """IRR on all cash flows, computed on first use. NaN when the flows never change sign."""
        return irr_annual(self.cash_flows)


def projected_price(price: float, growth: float, months: int) -> float:
    """Price after `months` of compound growth at `growth` a year."""
    return price * (1 + growth) ** (months / 12)


def evaluate(p: Purchase, sale_price: float) -> Outcome:
    months = p.months

    duty_bsd = bsd(p.price)
    duty_absd = p.price * absd_rate(p.residency, p.nth_property)
    upfront = p.downpayment + duty_bsd + duty_absd + p.buying_legal_fees

    pmt = monthly_installment(p.loan, p.annual_interest_rate, p.loan_tenure_years)
    paid_months = min(months, p.loan_tenure_years * 12)
    outstanding = outstanding_balance(p.loan, p.annual_interest_rate, p.loan_tenure_years, paid_months)
    principal_repaid = p.loan - outstanding
    interest = pmt * paid_months - principal_repaid

    monthly_cost = p.monthly_maintenance + p.annual_property_tax / 12
    ssd = sale_price * ssd_rate(p.holding_years)
    selling = sale_price * p.selling_cost_rate

    flows = [-upfront]
    for m in range(1, months + 1):
        installment = pmt if m <= paid_months else 0.0
        flows.append(p.monthly_rent - monthly_cost - installment)
    flows[-1] += sale_price - ssd - selling - outstanding

    net = sum(flows)
    carry = pmt * paid_months + monthly_cost * months - p.monthly_rent * months
    cash_invested = max(upfront, upfront + carry)
    return Outcome(
        sale_price=sale_price,
        downpayment=p.downpayment,
        bsd=duty_bsd,
        absd=duty_absd,
        buying_legal_fees=p.buying_legal_fees,
        upfront_cash=upfront,
        monthly_installment=pmt,
        interest_paid=interest,
        principal_repaid=principal_repaid,
        outstanding_loan=outstanding,
        holding_costs=monthly_cost * months,
        rental_income=p.monthly_rent * months,
        ssd=ssd,
        selling_costs=selling,
        net_profit=net,
        cash_invested=cash_invested,
        roi=net / cash_invested,
        cash_flows=tuple(flows),
    )


def irr_annual(monthly_flows: list[float] | tuple[float, ...]) -> float:
    """Annualised IRR of monthly cash flows, by bisection. NaN only when no sign change."""
    flows = np.asarray(monthly_flows, dtype=float)
    if not ((flows > 0).any() and (flows < 0).any()):
        return math.nan
    t = np.arange(len(flows))

    def npv(rate: float) -> float:
        return float(np.sum(flows * (1 + rate) ** -t))

    # Monthly rate bracket. Anything outside it is not a plausible property return,
    # and (1 + rate) ** -t stays finite for holds of several decades.
    lo, hi = -0.5, 0.5
    f_lo, f_hi = npv(lo), npv(hi)
    if f_lo * f_hi > 0:
        return math.nan
    for _ in range(100):
        mid = (lo + hi) / 2
        f_mid = npv(mid)
        if f_lo * f_mid <= 0:
            hi = mid
        else:
            lo, f_lo = mid, f_mid
    return (1 + (lo + hi) / 2) ** 12 - 1


def _sale_terms(p: Purchase) -> tuple[float, float]:
    """Net profit is linear in the sale price: profit = base + keep * sale_price."""
    keep = 1 - ssd_rate(p.holding_years) - p.selling_cost_rate
    base = evaluate(p, sale_price=0.0).net_profit
    return base, keep


def profit_for_sale_prices(p: Purchase, sale_prices: np.ndarray) -> np.ndarray:
    """Net profit for many sale prices at once."""
    base, keep = _sale_terms(p)
    return base + np.asarray(sale_prices) * keep


def breakeven_appreciation(p: Purchase) -> float:
    """Annual price growth at which net profit is zero."""
    base, keep = _sale_terms(p)
    breakeven_price = -base / keep
    if breakeven_price <= 0:
        return -1.0  # profitable even if the unit became worthless
    return (breakeven_price / p.price) ** (12 / p.months) - 1
