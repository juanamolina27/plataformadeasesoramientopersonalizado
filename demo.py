"""
Demo end-to-end del motor (módulos NLP + Profiling).

Tres personas de prueba diseñadas para mostrar comportamientos distintos:

1. María (35) - Conservadora coherente. Declara y revela bajo riesgo.
2. Juan  (28) - Caso peligroso: declara agresivo pero el lenguaje
                revela alta aversión a pérdidas y FOMO.
3. Sofía (45) - Inversora experimentada, perfil moderado coherente.

La idea es ver cómo el perfilamiento dual detecta el caso 2,
que es exactamente el problema que un cuestionario tradicional pasaría
por alto.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Permite ejecutar como script directo
sys.path.insert(0, str(Path(__file__).parent))

from src.nlp.extractor import RuleBasedExtractor
from src.profiling.risk_profile import build_risk_profile, diagnose_profile


CASOS = {
    "María (35) - Conservadora coherente": """\
Tengo 35 años, trabajo en relación de dependencia y gano 1500 USD por mes.
Gasto unos 1000 USD. Junté 15000 USD ahorrados y quiero invertirlos para
comprar una casa en 7 años, necesito juntar 80 mil USD para la entrega.
También me gustaría empezar a ahorrar para mi retiro a largo plazo, en
unos 30 años. No quiero perder plata, soy conservadora, prefiero algo
seguro y dormir tranquila.""",

    "Juan (28) - Caso peligroso (gap)": """\
Tengo 28 años, soy monotributista y mis ingresos varían entre 800 y 1500 USD.
Tengo 5000 USD ahorrados. Soy súper agresivo, quiero todo o nada,
busco growth solo. Quiero doblar la plata en un año, todos están ganando
con cripto y se me está escapando, quiero entrar al próximo bitcoin antes
que suba. Eso sí, me moriría si pierdo lo que tengo, no podría perder
todo lo que junté con tanto esfuerzo, ya me pasó una vez y no quiero
pasar por eso de nuevo.""",

    "Sofía (45) - Moderada experimentada": """\
Tengo 45 años, ingreso estable de 3000 USD por mes, gastos de 1800.
Invierto hace 10 años, tengo experiencia con CEDEARs y bonos.
Junté 80000 USD para invertir. Mi meta principal es el retiro en 20 años,
quiero llegar a 500 mil USD. También quiero ayudar a mis hijos con la
universidad, calculo 30 mil USD en 8 años. Busco un perfil moderado,
algo balanceado, con algo de riesgo pero no extremo.""",
}


def run():
    extractor = RuleBasedExtractor()

    for nombre, texto in CASOS.items():
        print("=" * 78)
        print(f"CASO: {nombre}")
        print("=" * 78)

        ctx = extractor.extract(texto)

        print(f"\nEdad: {ctx.age}")
        print(f"Experiencia: {ctx.investment_experience}")
        print(f"Ingreso/Gastos: {ctx.financial.monthly_income} / {ctx.financial.monthly_expenses}")
        print(f"Ahorros: {ctx.financial.total_savings}")
        print(f"Estabilidad: {ctx.financial.income_stability}")
        print(f"Tasa de ahorro: {ctx.financial.savings_rate}")

        print(f"\nMetas detectadas ({len(ctx.goals)}):")
        for g in ctx.goals:
            ret = g.required_real_return()
            print(f"  - {g.name}: {g.target_amount} {g.currency.value} "
                  f"a {g.horizon_years}a, prioridad {g.priority.value}, "
                  f"retorno real req: {ret:.1%}" if ret == ret else
                  f"  - {g.name}: {g.target_amount} {g.currency.value} a {g.horizon_years}a")

        print(f"\nRiesgo declarado: {ctx.self_declared_risk}")

        b = ctx.behavioral
        print("\nSeñales conductuales:")
        print(f"  Aversión a pérdidas: {b.loss_aversion_score}")
        print(f"  FOMO:                {b.fomo_score}")
        print(f"  Sobreconfianza:      {b.overconfidence_score}")
        print(f"  Cortoplacismo:       {b.short_termism_score}")
        print(f"  Home bias:           {b.home_bias_score}")
        print(f"  Anclaje:             {b.anchoring_score}")
        if b.detected_phrases:
            print("  Frases detectadas:")
            for p in b.detected_phrases:
                print(f"    · {p}")

        profile = build_risk_profile(ctx)
        print(f"\n--- PERFIL DE RIESGO ---")
        print(f"  Declarado:   {profile.declared.value}")
        print(f"  Revelado:    {profile.revealed.value}")
        print(f"  Gap:         {profile.gap:+d}")
        print(f"  Efectivo:    {profile.effective.value}  (el que se usará)")
        print(f"  Confianza:   {profile.confidence:.0%}")

        msgs = diagnose_profile(profile)
        if msgs:
            print("\n--- DIAGNÓSTICO ---")
            for m in msgs:
                print(f"  • {m}")
        print()


if __name__ == "__main__":
    run()
