"""
Demo end-to-end completo: NLP → Profiling → Asset Allocation.

Para cada caso de prueba:
  1. Extrae contexto del texto en lenguaje natural
  2. Construye perfil de riesgo dual
  3. Para cada meta, optimiza una sub-cartera
  4. Reporta pesos, métricas y probabilidad de éxito

Comparamos también dos métodos de optimización (BL+Markowitz vs Risk Parity)
para que se vea la diferencia y se pueda discutir en la tesis.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.allocation.policy import build_subportfolio
from src.models import Currency, Goal, GoalPriority
from src.nlp.extractor import RuleBasedExtractor
from src.profiling.risk_profile import build_risk_profile, diagnose_profile


CASOS = {
    "Sofía (45) - Moderada experimentada": (
        """\
Tengo 45 años, ingreso estable de 3000 USD por mes, gastos de 1800.
Invierto hace 10 años, tengo experiencia con CEDEARs y bonos.
Junté 80000 USD para invertir. Mi meta principal es el retiro en 20 años,
quiero llegar a 500 mil USD. También quiero ayudar a mis hijos con la
universidad, calculo 30 mil USD en 8 años. Busco un perfil moderado,
algo balanceado, con algo de riesgo pero no extremo.""",
        # Metas explícitas con capital asignado (el NLP las detecta vagas,
        # acá las completamos para el demo)
        [
            Goal(
                name="Retiro",
                target_amount=500_000,
                currency=Currency.USD,
                horizon_years=20,
                priority=GoalPriority.ESSENTIAL,
                initial_capital=60_000,
                monthly_contribution=800,
            ),
            Goal(
                name="Universidad hijos",
                target_amount=30_000,
                currency=Currency.USD,
                horizon_years=8,
                priority=GoalPriority.ESSENTIAL,
                initial_capital=20_000,
                monthly_contribution=200,
            ),
        ],
    ),
    "Juan (28) - Caso con gap conductual": (
        """\
Tengo 28 años, soy monotributista y mis ingresos varían entre 800 y 1500 USD.
Tengo 5000 USD ahorrados. Soy súper agresivo, quiero todo o nada,
busco growth solo. Quiero doblar la plata en un año, todos están ganando
con cripto y se me está escapando, quiero entrar al próximo bitcoin antes
que suba. Eso sí, me moriría si pierdo lo que tengo, no podría perder
todo lo que junté con tanto esfuerzo.""",
        [
            Goal(
                name="Capital crecimiento",
                target_amount=15_000,
                currency=Currency.USD,
                horizon_years=5,
                priority=GoalPriority.IMPORTANT,
                initial_capital=5_000,
                monthly_contribution=100,
            ),
        ],
    ),
}


def fmt_pct(x):
    return f"{x*100:6.2f}%"


def print_subportfolio(sp, diag, label=""):
    g = sp.goal
    print(f"\n  ── Sub-cartera: {g.name} ─────────────────────────")
    print(f"     Target: {g.target_amount:,.0f} {g.currency.value} en {g.horizon_years}a")
    print(f"     Capital inicial: {g.initial_capital:,.0f} | Aporte/mes: {g.monthly_contribution:,.0f}")
    if "target_return" in diag and diag["target_return"] is not None:
        print(f"     Retorno requerido (clipeado por perfil): {fmt_pct(diag['target_return'])}")
    if "fallback" in diag:
        print(f"     [Fallback: {diag['fallback']}]")

    print(f"\n     Pesos {label}:")
    sorted_alloc = sorted(sp.allocations, key=lambda a: a.weight, reverse=True)
    for a in sorted_alloc:
        bar = "█" * int(a.weight * 50)
        print(f"       {a.ticker:12s} {fmt_pct(a.weight)}  {bar}")
        print(f"                    └ clase: {a.asset_class}, {a.currency.value}")

    print(f"\n     Métricas:")
    print(f"       Retorno esperado anual: {fmt_pct(sp.expected_return)}")
    print(f"       Volatilidad anual:      {fmt_pct(sp.expected_volatility)}")
    print(f"       VaR 95% (1 año):        {fmt_pct(sp.var_95)}")
    print(f"       CVaR 95% (1 año):       {fmt_pct(sp.cvar_95)}")
    if sp.success_probability == sp.success_probability:
        print(f"       Prob. alcanzar meta:    {fmt_pct(sp.success_probability)}")

    warnings = diag.get("feasibility_warnings", [])
    if warnings:
        print(f"\n     ⚠ Advertencias sobre la meta:")
        for w in warnings:
            print(f"       {w}")


def main():
    extractor = RuleBasedExtractor()

    for nombre, (texto, goals) in CASOS.items():
        print("\n" + "═" * 78)
        print(f"  {nombre}")
        print("═" * 78)

        ctx = extractor.extract(texto)
        # Inyectamos las metas estructuradas (en producción saldrían del NLP)
        ctx.goals = goals

        profile = build_risk_profile(ctx)
        print(f"\n  Perfil de riesgo:")
        print(f"    Declarado: {profile.declared.value}")
        print(f"    Revelado:  {profile.revealed.value}")
        print(f"    Efectivo:  {profile.effective.value}  [el que usamos]")
        print(f"    Gap:       {profile.gap:+d}   |   Confianza: {profile.confidence:.0%}")

        for msg in diagnose_profile(profile):
            print(f"    ⚠ {msg}")

        # Construir sub-carteras con BL + Markowitz
        print(f"\n  Método: Black-Litterman + Mean-Variance")
        for goal in goals:
            sp, diag = build_subportfolio(goal, profile, ctx.behavioral,
                                          method="black_litterman_meanvar")
            print_subportfolio(sp, diag)

        # Comparar con risk parity para una meta
        if goals:
            print(f"\n  ── Comparación: misma meta con Risk Parity ──")
            sp_rp, diag_rp = build_subportfolio(
                goals[0], profile, ctx.behavioral, method="risk_parity"
            )
            print_subportfolio(sp_rp, diag_rp, label="(Risk Parity)")

        print()


if __name__ == "__main__":
    main()
