"""
Demo end-to-end completo del motor de asesoramiento.

Pipeline:
  Texto del usuario
    → NLP (extracción de contexto)
    → Profiling (perfil dual)
    → Allocation (cartera por meta)
    → Stress test (escenarios + Monte Carlo)
    → Explain (narrativa completa)

Output: una explicación en markdown que es exactamente lo que va a
mostrarse en la app Streamlit.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd

from src.allocation.policy import build_subportfolio
from src.assets.universe import covariance_matrix, expected_returns_vector
from src.backtest.stress_test import run_stress_test
from src.explain.template_explainer import explain_recommendation
from src.models import Currency, Goal, GoalPriority
from src.nlp.extractor import RuleBasedExtractor
from src.profiling.risk_profile import build_risk_profile


TEXTO_USUARIO = """\
Tengo 38 años, vivo en Buenos Aires y trabajo en relación de dependencia en
una empresa de tecnología. Gano 4500 USD por mes y mis gastos son de unos
2200. Tengo 50000 USD ahorrados y vengo invirtiendo desde hace 5 años con
CEDEARs y algo de bonos AR. Soy moderado tirando a agresivo, no me asusta
la volatilidad si el horizonte es largo, pero tampoco quiero apostar todo
a una carta. Mi meta principal es la jubilación, calculo 600 mil USD en 25
años. También me gustaría comprarme un departamento más grande en 8 años,
necesito juntar 100 mil USD para la entrega.
"""

GOALS_ESTRUCTURADAS = [
    Goal(
        name="Jubilación",
        target_amount=600_000,
        currency=Currency.USD,
        horizon_years=25,
        priority=GoalPriority.ESSENTIAL,
        initial_capital=35_000,
        monthly_contribution=1500,
    ),
    Goal(
        name="Departamento",
        target_amount=100_000,
        currency=Currency.USD,
        horizon_years=8,
        priority=GoalPriority.ESSENTIAL,
        initial_capital=15_000,
        monthly_contribution=500,
    ),
]


def main():
    print("=" * 78)
    print("PIPELINE COMPLETO DEL MOTOR")
    print("=" * 78)

    # 1) NLP
    print("\n[1/5] Extrayendo contexto del texto del usuario...")
    extractor = RuleBasedExtractor()
    ctx = extractor.extract(TEXTO_USUARIO)
    ctx.goals = GOALS_ESTRUCTURADAS  # inyectamos las metas estructuradas
    print(f"      Edad: {ctx.age}, Experiencia: {ctx.investment_experience}")
    print(f"      Ingreso: {ctx.financial.monthly_income}, Ahorros: {ctx.financial.total_savings}")
    print(f"      Riesgo declarado: {ctx.self_declared_risk}")
    print(f"      Metas: {len(ctx.goals)} detectadas")

    # 2) Perfilamiento
    print("\n[2/5] Construyendo perfil de riesgo dual...")
    profile = build_risk_profile(ctx)
    print(f"      Declarado: {profile.declared.value}")
    print(f"      Revelado:  {profile.revealed.value}")
    print(f"      Efectivo:  {profile.effective.value}")
    print(f"      Confianza: {profile.confidence:.0%}")

    # 3) Allocation: una cartera por meta. Tomamos la primera para la demo
    print("\n[3/5] Optimizando cartera para la primera meta...")
    goal = ctx.goals[0]
    sub_portfolio, diagnostic = build_subportfolio(
        goal, profile, ctx.behavioral, method="black_litterman_meanvar"
    )
    print(f"      Meta: {goal.name}")
    print(f"      Activos en cartera: {len(sub_portfolio.allocations)}")
    print(f"      Retorno esperado: {sub_portfolio.expected_return:.2%}")
    print(f"      Volatilidad: {sub_portfolio.expected_volatility:.2%}")

    # 4) Stress test
    print("\n[4/5] Ejecutando stress test...")
    weights = pd.Series({a.ticker: a.weight for a in sub_portfolio.allocations})
    tickers = list(weights.index)
    mu = expected_returns_vector(tickers)
    cov = covariance_matrix(tickers)
    stress_report = run_stress_test(
        weights=weights,
        expected_returns=mu,
        cov=cov,
        initial_capital=goal.initial_capital,
        monthly_contribution=goal.monthly_contribution,
        horizon_years=goal.horizon_years,
        target=goal.target_amount,
        n_sims=5000,
    )
    worst = stress_report.historical_summary["Pérdida cartera"].max()
    print(f"      Peor escenario histórico: {worst:.2%}")
    print(f"      Mediana terminal (t-cópula): {stress_report.mc_tcopula.median_terminal:,.0f}")

    # 5) Explicabilidad
    print("\n[5/5] Generando explicación...")
    explanation = explain_recommendation(
        ctx=ctx,
        profile=profile,
        sub_portfolio=sub_portfolio,
        diagnostic=diagnostic,
        stress_report=stress_report,
    )

    # Render
    print("\n" + "=" * 78)
    print("EXPLICACIÓN GENERADA")
    print("=" * 78)
    print()
    print(explanation.to_markdown())


if __name__ == "__main__":
    main()
