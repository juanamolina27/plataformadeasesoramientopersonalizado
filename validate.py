"""
Validación del módulo de asset allocation.

Dos validaciones críticas para defender en la tesis:

(A) Cross-check vs PyPortfolioOpt
    Verifica que la implementación propia con cvxpy coincide con la
    librería estándar dentro de tolerancia. Si difieren, hay que
    investigar por qué.

(B) CMAs sintéticas vs empíricas
    Compara los retornos esperados y covarianzas de las CMAs sintéticas
    documentadas contra las estimadas a partir de datos históricos.
    Sirve para discutir trade-offs en la tesis.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd

from src.allocation.optimizers import (
    OptimizationConstraints,
    max_sharpe,
    mean_variance,
    min_volatility,
)
from src.allocation.pypfopt_wrapper import (
    HAS_PYPFOPT,
    cross_validate,
    pypfopt_efficient_return,
    pypfopt_hrp,
    pypfopt_max_sharpe,
    pypfopt_min_volatility,
)
from src.assets.data_loader import get_cma, load_history
from src.assets.universe import covariance_matrix, expected_returns_vector


# ---------------------------------------------------------------------------
# (A) Cross-check vs PyPortfolioOpt
# ---------------------------------------------------------------------------

def validation_a():
    print("=" * 78)
    print("(A) Cross-check: implementación propia vs PyPortfolioOpt")
    print("=" * 78)

    if not HAS_PYPFOPT:
        print("PyPortfolioOpt no instalado, saltando validación A.")
        return

    # Universo reducido (tickers internacionales líquidos para
    # focalizarnos en la validación numérica)
    tickers = ["VTI", "VXUS", "EEM", "BND", "TLT", "GLD", "VNQ"]
    mu = expected_returns_vector(tickers)
    cov = covariance_matrix(tickers)

    # ---- Min Volatility ----
    print("\n[Test 1] Min Volatility")
    own = min_volatility(cov)
    ref = pypfopt_min_volatility(cov)
    cv = cross_validate(own, ref, tolerance=0.02)
    print(f"  Max abs diff: {cv['max_abs_diff']:.4f}")
    print(f"  Coinciden:    {cv['agree']}")
    print(cv["side_by_side"].round(4))

    # ---- Max Sharpe ----
    print("\n[Test 2] Max Sharpe (rf=0.5%)")
    own = max_sharpe(mu, cov, risk_free=0.005)
    ref = pypfopt_max_sharpe(mu, cov, risk_free=0.005)
    cv = cross_validate(own, ref, tolerance=0.02)
    print(f"  Max abs diff: {cv['max_abs_diff']:.4f}")
    print(f"  Coinciden:    {cv['agree']}")
    print(cv["side_by_side"].round(4))

    # ---- Efficient Return ----
    print("\n[Test 3] Markowitz: target return 5%")
    target = 0.05
    own = mean_variance(mu, cov, target_return=target)
    ref = pypfopt_efficient_return(mu, cov, target_return=target)
    cv = cross_validate(own, ref, tolerance=0.02)
    print(f"  Max abs diff: {cv['max_abs_diff']:.4f}")
    print(f"  Coinciden:    {cv['agree']}")
    print(cv["side_by_side"].round(4))


# ---------------------------------------------------------------------------
# (B) Comparación CMAs sintéticas vs empíricas
# ---------------------------------------------------------------------------

def validation_b():
    print("\n" + "=" * 78)
    print("(B) CMAs sintéticas vs empíricas (yfinance)")
    print("=" * 78)

    tickers = ["VTI", "VXUS", "EEM", "BND", "TLT", "EMB", "GLD", "VNQ", "BTC"]

    print("\nIntentando descarga vía yfinance...")
    history = load_history(tickers, start="2015-01-01")
    available = [t for t in tickers if t in history]

    if len(available) < 3:
        print(f"⚠ Solo {len(available)} tickers disponibles vía yfinance "
              "(probablemente sin acceso a internet).")
        print("  Usando datos sintéticos generados desde las CMAs como demostración.")
        from src.assets.data_loader import generate_synthetic_history
        history = generate_synthetic_history(tickers, n_months=120, seed=42)
        available = list(history.keys())
        emp_source_label = "Sintético-MC"
    else:
        emp_source_label = "yfinance"

    from src.assets.data_loader import build_empirical_cma
    cma_emp = build_empirical_cma(history)
    cma_synth = get_cma(tickers, source="synthetic")

    print(f"\nFuente empírica: {emp_source_label}")
    print(f"Tickers disponibles: {len(available)}/{len(tickers)}")

    df = pd.DataFrame({
        "Sintético (CMA)": cma_synth.expected_returns.reindex(available),
        emp_source_label:  cma_emp.expected_returns.reindex(available),
    })
    print(f"\n--- Retornos esperados anuales reales ---")
    print(df.map(lambda x: f"{x:7.2%}"))

    vol_synth = pd.Series(np.sqrt(np.diag(cma_synth.covariance.values)),
                          index=cma_synth.covariance.index).reindex(available)
    vol_emp = pd.Series(np.sqrt(np.diag(cma_emp.covariance.values)),
                        index=cma_emp.covariance.index).reindex(available)
    df_vol = pd.DataFrame({
        "Sintético (CMA)": vol_synth,
        emp_source_label:  vol_emp,
    })
    print(f"\n--- Volatilidades anuales ---")
    print(df_vol.map(lambda x: f"{x:7.2%}"))

    # Min-Vol con cada CMA
    print(f"\n--- Pesos Min-Vol con cada CMA ---")
    cov_synth = cma_synth.covariance.loc[available, available]
    cov_emp = cma_emp.covariance.loc[available, available]
    w_synth = min_volatility(cov_synth)
    w_emp = min_volatility(cov_emp)
    df_w = pd.DataFrame({
        "Sintético": w_synth,
        emp_source_label: w_emp,
    })
    print(df_w.map(lambda x: f"{x:7.2%}"))


def validation_c():
    print("\n" + "=" * 78)
    print("(C) HRP (López de Prado 2016) vs Risk Parity clásico")
    print("=" * 78)

    if not HAS_PYPFOPT:
        return

    tickers = ["VTI", "VXUS", "EEM", "BND", "TLT", "EMB", "GLD", "VNQ"]
    history = load_history(tickers, start="2015-01-01")
    available = [t for t in tickers if t in history]
    if len(available) < 3:
        from src.assets.data_loader import generate_synthetic_history
        history = generate_synthetic_history(tickers, n_months=120, seed=42)
        available = list(history.keys())
        print("(usando datos sintéticos como fallback)")

    rets = pd.DataFrame({t: history[t].monthly_returns for t in available}).dropna()
    print(f"\nObservaciones mensuales alineadas: {len(rets)}")

    w_hrp = pypfopt_hrp(rets)
    print(f"\nPesos HRP:")
    for t, w in w_hrp.sort_values(ascending=False).items():
        print(f"  {t:6s} {w:7.2%}")

    from src.allocation.optimizers import risk_parity
    cov_emp = rets.cov() * 12
    w_rp = risk_parity(cov_emp)
    print(f"\nPesos Risk Parity clásico:")
    for t, w in w_rp.sort_values(ascending=False).items():
        print(f"  {t:6s} {w:7.2%}")

    diff = (w_hrp - w_rp).abs().sum()
    print(f"\nDiferencia L1 entre HRP y RP clásico: {diff:.4f}")
    print("(Una diferencia >0.10 indica que clustering jerárquico está "
          "agrupando activos correlacionados de forma sustancialmente distinta "
          "al risk parity ingenuo.)")


if __name__ == "__main__":
    validation_a()
    validation_b()
    validation_c()
