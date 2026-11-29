"""
Broker cost presets, decomposed into their real components.

The engine consumes a single round-trip number (:class:`~hgs1.config.CostModel`),
which is the right contract for a backtest loop but hides where the money goes.
A ``BrokerPreset`` keeps the decomposition — spread, commission, slippage — so
that a cost assumption can be argued with rather than just asserted.

Accounting convention
---------------------
Per round trip you pay:

* **one full spread** — you buy at the ask and sell at the bid, so the spread is
  crossed once per round trip, not twice;
* **commission on both sides** — Exness quotes commission *per lot, per side*,
  so a round turn is ``2 x`` the quoted figure;
* **slippage on both sides** — modelled as a per-side constant. This is the
  softest of the three assumptions and the one most worth stress-testing.

Everything is normalised to **$/oz of price** so it can be compared directly
against ATR, against a take-profit distance, or against the expected price
travel over a holding period. A 1.0 lot is 100 oz, so ``$7.00/lot`` of
commission is ``$0.07/oz``.

Figures below are from Exness's published contract specifications (August 2026)
plus a realistic — not advertised-minimum — spread for the London/NY overlap.
"Spread from 0.0" is a *minimum*, not a typical. Re-measure against your own
account before trusting any of it: spreads are account-, server- and
jurisdiction-dependent, and they widen hard around data releases.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from .config import CostModel

OZ_PER_LOT = 100.0


@dataclass(frozen=True)
class BrokerPreset:
    """A cost assumption with its components kept visible."""

    name: str
    description: str
    spread_per_oz: float                  # $/oz, crossed once per round trip
    commission_per_lot_per_side: float    # USD per 1.0 lot, each side
    slippage_per_oz_per_side: float       # $/oz, each side

    # ---- derived ------------------------------------------------------ #
    @property
    def commission_per_oz_round_trip(self) -> float:
        return 2.0 * self.commission_per_lot_per_side / OZ_PER_LOT

    @property
    def slippage_per_oz_round_trip(self) -> float:
        return 2.0 * self.slippage_per_oz_per_side

    @property
    def round_trip_cost_per_oz(self) -> float:
        """All-in round-trip friction in $/oz — what the engine actually charges."""
        return (
            self.spread_per_oz
            + self.commission_per_oz_round_trip
            + self.slippage_per_oz_round_trip
        )

    @property
    def round_trip_cost_per_lot(self) -> float:
        return self.round_trip_cost_per_oz * OZ_PER_LOT

    def cost_model(self) -> CostModel:
        """Collapse the preset into the engine's cost contract."""
        return CostModel(round_trip_cost_per_oz=self.round_trip_cost_per_oz)

    def breakdown(self) -> Dict[str, float]:
        """Component contributions in $/oz, for reporting."""
        return {
            "spread": self.spread_per_oz,
            "commission": self.commission_per_oz_round_trip,
            "slippage": self.slippage_per_oz_round_trip,
            "total": self.round_trip_cost_per_oz,
        }


# --------------------------------------------------------------------------- #
# Presets
# --------------------------------------------------------------------------- #
# Slippage default: 0.02 $/oz (2 points) per side. Exness publishes a
# "slippage-free range" for XAUUSD of 0 to 3x spread and commission-based
# accounts fold the commission into that range, so this is a deliberately
# unglamorous assumption rather than a worst case. Raise it and re-run before
# believing any result that depends on it.
_DEFAULT_SLIPPAGE = 0.02

EXNESS_STANDARD = BrokerPreset(
    name="exness-standard",
    description="Exness Standard: no commission, wider spread",
    # Typical XAUUSD spread in the overlap; widens materially outside it.
    spread_per_oz=0.25,
    commission_per_lot_per_side=0.0,
    slippage_per_oz_per_side=_DEFAULT_SLIPPAGE,
)

EXNESS_RAW_SPREAD = BrokerPreset(
    name="exness-raw",
    description="Exness Raw Spread: $3.50/lot/side on XAUUSD",
    spread_per_oz=0.10,      # "from 0.0"; 0.10 is a realistic overlap figure
    commission_per_lot_per_side=3.50,
    slippage_per_oz_per_side=_DEFAULT_SLIPPAGE,
)

EXNESS_ZERO = BrokerPreset(
    name="exness-zero",
    description="Exness Zero: $5.50/lot/side on XAUUSD, 0.0 spread ~95% of the day",
    spread_per_oz=0.02,      # not truly 0 once news and rollover are included
    commission_per_lot_per_side=5.50,
    slippage_per_oz_per_side=_DEFAULT_SLIPPAGE,
)

SPEC_DEFAULT = BrokerPreset(
    name="spec",
    description="H_GS1 specification default: flat $0.35/oz round trip",
    spread_per_oz=0.35,
    commission_per_lot_per_side=0.0,
    slippage_per_oz_per_side=0.0,
)

FRICTIONLESS = BrokerPreset(
    name="frictionless",
    description="No costs — diagnostic only, never a result",
    spread_per_oz=0.0,
    commission_per_lot_per_side=0.0,
    slippage_per_oz_per_side=0.0,
)

PRESETS: Dict[str, BrokerPreset] = {
    p.name: p
    for p in (EXNESS_STANDARD, EXNESS_RAW_SPREAD, EXNESS_ZERO, SPEC_DEFAULT, FRICTIONLESS)
}


def get_preset(name: str) -> BrokerPreset:
    """Look up a preset by name, with a helpful error listing the options."""
    try:
        return PRESETS[name]
    except KeyError:
        raise KeyError(
            f"unknown broker preset {name!r}; available: {sorted(PRESETS)}"
        ) from None


def comparison_table() -> str:
    """Side-by-side cost comparison of every preset, in $/oz and $/lot."""
    lines = [
        f"  {'preset':<18} {'spread':>8} {'comm':>8} {'slip':>8} {'TOTAL':>9} {'$/lot':>9}",
        "  " + "-" * 64,
    ]
    for preset in PRESETS.values():
        b = preset.breakdown()
        lines.append(
            f"  {preset.name:<18} {b['spread']:>8.3f} {b['commission']:>8.3f} "
            f"{b['slippage']:>8.3f} {b['total']:>9.3f} {preset.round_trip_cost_per_lot:>9.2f}"
        )
    lines.append("")
    lines.append("  All figures are $/oz round trip except the last column ($/1.0 lot).")
    return "\n".join(lines)
