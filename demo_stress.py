"""
Demo del módulo de stress testing.

Genera una cartera real con el motor (caso Sofía) y le aplica:
  1. Los 5 escenarios históricos
  2. Tres simuladores Monte Carlo (normal, t-cópula, régimen)
  3. Reporte unificado con warnings accionables
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd

from src.allocation.policy import build_subportfolio
from src.assets.universe import covariance_matrix, expected_returns_vector
from src.backtest.stress_test import (
    get_path_percentiles,
    get_scenario_contributions,
    run_stress_test,
)
from src.models import (
    BehavioralSignals,
    Currency,
    Goal,
    GoalPriority,
    RiskLevel,
    RiskProfile,
)


def fmt_money(x):
    return f"{x:,.0f}"


def fmt_pct(x):
    return f"{x*100:6.2f}%"


def main():
    # 1) Construir una cartera con el motor (caso Sofía moderado)
    goal = Goal(
        name="Retiro",
        target_amount=500_000,
        currency=Currency.USD,
        horizon_years=20,
        priority=GoalPriority.ESSENTIAL,
        initial_capital=80_000,
        monthly_contribution=1000,
    )
    profile = RiskProfile(
        declared=RiskLevel.MODERATE,
        revealed=RiskLevel.MODERATE,
        confidence=0.75,
    )
    signals = BehavioralSignals(loss_aversion_score=0.2)

    print("=" * 78)
    print("Construyendo cartera para meta 'Retiro' ...")
    print("=" * 78)
    sp, diag = build_subportfolio(goal, profile, signals,
                                  method="black_litterman_meanvar")

    weights = pd.Series(
        {a.ticker: a.weight for a in sp.allocations},
        name="weights",
    )
    print("\nPesos de la cartera:")
    for t, w in weights.sort_values(ascending=False).items():
        print(f"  {t:12s} {fmt_pct(w)}")

    # 2) Construir vectores de expected_returns y cov para esos tickers
    tickers = list(weights.index)
    mu = expected_returns_vector(tickers)
    cov = covariance_matrix(tickers)

    # 3) Ejecutar suite completa de stress test
    print("\n" + "=" * 78)
    print("Ejecutando stress test (escenarios históricos + Monte Carlo)...")
    print("=" * 78)
    report = run_stress_test(
        weights=weights,
        expected_returns=mu,
        cov=cov,
        initial_capital=goal.initial_capital,
        monthly_contribution=goal.monthly_contribution,
        horizon_years=goal.horizon_years,
        target=goal.target_amount,
        n_sims=5000,
    )

    # 4) Reportar escenarios históricos
    print("\n--- Escenarios históricos ---")
    df_hist = report.historical_summary.copy()
    df_hist["Pérdida cartera"] = df_hist["Pérdida cartera"].apply(lambda x: f"{x:7.2%}")
    print(df_hist.to_string())

    print("\n--- Detalle del peor escenario ---")
    losses = {k: v["portfolio_loss"] for k, v in report.historical_details.items()}
    worst_key = max(losses, key=losses.get)
    worst = report.historical_details[worst_key]
    print(f"Escenario: {worst['scenario_name']}")
    print(f"Período:   {worst['period']}")
    print(f"Pérdida cartera: {fmt_pct(worst['portfolio_loss'])}")
    print("\n  3 activos que MÁS aportan a la pérdida:")
    contrib_df = get_scenario_contributions(worst)
    for ticker, row in contrib_df.head(3).iterrows():
        print(f"    {ticker:8s} contrib={row['Contribución a la cartera']:7.2%}, "
              f"shock={row['Shock individual del activo']:7.2%}")
    print("  3 activos que MEJOR performaron:")
    for ticker, row in contrib_df.tail(3).iterrows():
        print(f"    {ticker:8s} contrib={row['Contribución a la cartera']:+7.2%}, "
              f"shock={row['Shock individual del activo']:+7.2%}")

    # 5) Reportar Monte Carlo
    print("\n--- Comparación Monte Carlo (3 modelos) ---")
    mc_df = report.methods_comparison.copy()
    for col in ["Mediana terminal", "Percentil 5%", "Percentil 95%"]:
        mc_df[col] = mc_df[col].apply(fmt_money)
    for col in ["P(meta alcanzada)", "Drawdown medio"]:
        mc_df[col] = mc_df[col].apply(fmt_pct)
    print(mc_df.to_string())

    # 6) Percentiles del path bajo t-cópula (lo que más nos importa para tail risk)
    print("\n--- Fan chart del path con cópula t-Student ---")
    pcts = get_path_percentiles(report.mc_tcopula)
    pcts_sample = pcts.iloc[::max(len(pcts) // 8, 1)]
    pcts_sample_fmt = pcts_sample.applymap(fmt_money) if hasattr(pcts_sample, "applymap") \
        else pcts_sample.map(fmt_money)
    print(pcts_sample_fmt.to_string())

    # 7) Distribución de # de crisis (régimen)
    if hasattr(report.mc_regime, "crises_distribution"):
        print("\n--- Régimen mixto: distribución de # crisis en 20 años ---")
        d = report.mc_regime.crises_distribution
        for n, count in d.items():
            print(f"  {int(n)} crisis: {count:>5d} simulaciones ({count/5000:.1%})")

    # 8) Warnings accionables
    print("\n--- Warnings y recomendaciones ---")
    if report.warnings:
        for w in report.warnings:
            print(f"  ⚠ {w}\n")
    else:
        print("  (sin advertencias críticas)")


if __name__ == "__main__":
    main()
