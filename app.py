"""App Streamlit de la Plataforma de Asesoramiento Personalizado.

Pipeline integrado en 6 tabs:
  1. Contame tu situación  - input en lenguaje natural + extracción
  2. Tu perfil de inversor - perfil dual (declarado vs revelado) + señales
  3. Tu cartera sugerida   - sub-cartera por meta con torta y métricas
  4. ¿Qué pasa si hay crisis? - escenarios históricos + Monte Carlo
  5. Comparar enfoques     - distintos métodos de optimización lado a lado
  6. Sobre esta plataforma - marco teórico, supuestos y referencias

Para ejecutar:
    streamlit run app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

from src.allocation.policy import build_subportfolio
from src.allocation.pypfopt_wrapper import HAS_PYPFOPT, pypfopt_hrp
from src.assets.universe import UNIVERSE, covariance_matrix, expected_returns_vector
from src.backtest.stress_test import (
    get_path_percentiles,
    get_scenario_contributions,
    run_stress_test,
)
from src.explain.template_explainer import explain_recommendation
from src.explain.types import SectionLevel
from src.explain.visualizations import (
    behavioral_signals_bars,
    fan_chart,
    gauge_risk_profile,
    methods_comparison_bars,
    methods_weights_comparison,
    portfolio_pie,
    scenario_contributions_bars,
    stress_scenarios_bars,
    success_gauge,
    terminal_distribution_hist,
)
from src.models import (
    BehavioralSignals,
    Currency,
    Goal,
    GoalPriority,
    InvestorContext,
    RiskLevel,
)
from src.nlp.extractor import RuleBasedExtractor
from src.profiling.risk_profile import build_risk_profile, diagnose_profile


# ---------------------------------------------------------------------------
# Configuración de la página
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Plataforma de Asesoramiento Personalizado",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# CSS custom: refinamiento estético dark/gold con tipografía serif
# ---------------------------------------------------------------------------

st.markdown("""
<style>
/* Importar tipografías académicas */
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,300;8..60,400;8..60,500;8..60,600;8..60,700&family=Inter:wght@400;500;600&display=swap');

/* Aplicar serif a títulos y cuerpo */
html, body, [class*="css"] {
    font-family: 'Source Serif 4', 'Source Serif Pro', Georgia, serif !important;
}

h1, h2, h3, h4, h5, h6 {
    font-family: 'Source Serif 4', Georgia, serif !important;
    font-weight: 600 !important;
    letter-spacing: -0.01em;
}

h1 {
    color: #E8E6E1 !important;
    border-bottom: 1px solid #C9A961;
    padding-bottom: 0.5rem;
    margin-bottom: 1.5rem !important;
}

/* Sans serif para datos numéricos en métricas */
[data-testid="stMetricValue"] {
    font-family: 'Inter', system-ui, sans-serif !important;
    font-weight: 600 !important;
    font-size: 1.8rem !important;
    color: #E8E6E1 !important;
}

[data-testid="stMetricLabel"] {
    font-family: 'Source Serif 4', Georgia, serif !important;
    color: #8B95A5 !important;
    font-size: 0.9rem !important;
}

/* Cards de métricas con borde dorado sutil */
[data-testid="stMetric"] {
    background-color: #1A2332;
    border: 1px solid #2A3543;
    border-radius: 4px;
    padding: 1rem;
    border-left: 3px solid #C9A961;
}

/* Botones primarios en dorado */
.stButton > button[kind="primary"] {
    background-color: #C9A961 !important;
    color: #0F1419 !important;
    font-family: 'Source Serif 4', Georgia, serif !important;
    font-weight: 600 !important;
    border: none !important;
    border-radius: 2px !important;
    letter-spacing: 0.02em;
}

.stButton > button[kind="primary"]:hover {
    background-color: #D4B673 !important;
}

/* Botones secundarios con borde sutil */
.stButton > button[kind="secondary"] {
    background-color: transparent !important;
    color: #E8E6E1 !important;
    border: 1px solid #3D4A5C !important;
    font-family: 'Source Serif 4', Georgia, serif !important;
    border-radius: 2px !important;
}

.stButton > button[kind="secondary"]:hover {
    border-color: #C9A961 !important;
    color: #C9A961 !important;
}

/* Tabs con underline dorado en activo */
.stTabs [data-baseweb="tab-list"] {
    gap: 0;
    border-bottom: 1px solid #2A3543;
}

.stTabs [data-baseweb="tab"] {
    font-family: 'Source Serif 4', Georgia, serif !important;
    font-size: 1rem !important;
    color: #8B95A5 !important;
    padding: 0.75rem 1.25rem !important;
    background-color: transparent !important;
}

.stTabs [aria-selected="true"] {
    color: #C9A961 !important;
    border-bottom: 2px solid #C9A961 !important;
    background-color: transparent !important;
}

/* Sidebar con fondo más oscuro y borde dorado */
[data-testid="stSidebar"] {
    background-color: #0A0F14;
    border-right: 1px solid #2A3543;
}

[data-testid="stSidebar"] h2 {
    color: #C9A961 !important;
    font-size: 1.3rem !important;
    border-bottom: 1px solid #2A3543;
    padding-bottom: 0.5rem;
}

/* Divisores más sutiles */
hr {
    border-color: #2A3543 !important;
    margin: 1.5rem 0 !important;
}

/* Expandibles */
[data-testid="stExpander"] {
    background-color: #1A2332 !important;
    border: 1px solid #2A3543 !important;
    border-radius: 4px !important;
}

/* Text inputs y selects */
.stTextInput input, .stTextArea textarea, .stSelectbox > div > div, .stNumberInput input {
    background-color: #1A2332 !important;
    border-color: #3D4A5C !important;
    color: #E8E6E1 !important;
    font-family: 'Source Serif 4', Georgia, serif !important;
}

/* Captions */
.stCaption, [data-testid="stCaptionContainer"] {
    color: #8B95A5 !important;
    font-style: italic;
}

/* Info, warning, success boxes - bordes laterales temáticos */
[data-testid="stAlert"] {
    border-radius: 2px !important;
    border-left-width: 3px !important;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid #2A3543;
    border-radius: 4px;
}

/* Title del app */
.main h1:first-of-type {
    color: #E8E6E1 !important;
    font-size: 2.5rem !important;
    font-weight: 600 !important;
    border-bottom: 2px solid #C9A961 !important;
    padding-bottom: 0.75rem !important;
    margin-bottom: 1.5rem !important;
}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Estado de sesión
# ---------------------------------------------------------------------------

def init_state():
    defaults = {
        "user_text": "",
        "investor_context": None,
        "risk_profile": None,
        "goals": [],
        "selected_goal_idx": 0,
        "sub_portfolio": None,
        "diagnostic": None,
        "stress_report": None,
        "explanation": None,
        "method": "black_litterman_meanvar",
        "restrictions": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_state()

DEFAULT_METHOD = "black_litterman_meanvar"
DEFAULT_CMA_SOURCE = "synthetic"
DEFAULT_N_SIMS = 5000


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## Plataforma de Asesoramiento Personalizado")
    st.caption("Tu inversión, pensada para vos")

    st.divider()

    st.markdown(
        "Esta herramienta analiza tu situación financiera **en tus propias "
        "palabras** y te arma una cartera de inversión orientada a tus metas, "
        "con una explicación clara de qué esperar."
    )

    st.markdown("**Para usarla:**")
    st.markdown(
        "1. Contá tu situación en la primera pestaña\n"
        "2. Revisá tu perfil de inversor\n"
        "3. Mirá la cartera sugerida\n"
        "4. Probá qué pasa si hay una crisis"
    )

    if st.button("Empezar de nuevo", use_container_width=True):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()

    st.divider()

    expert_mode = st.toggle(
        "Modo experto",
        value=False,
        help="Activá esta opción para acceder a parámetros técnicos del modelo. "
             "Pensado para revisores académicos.",
    )
    st.session_state["expert_mode"] = expert_mode

    if expert_mode:
        st.markdown("#### Parámetros técnicos")

        method = st.selectbox(
            "Método de optimización",
            options=[
                ("black_litterman_meanvar", "Black-Litterman + Markowitz (recomendado)"),
                ("max_sharpe", "Max Sharpe"),
                ("min_vol", "Mínima varianza"),
                ("risk_parity", "Risk Parity"),
            ],
            format_func=lambda x: x[1],
            index=0,
        )
        st.session_state["method"] = method[0]

        cma_source = st.selectbox(
            "Fuente de retornos esperados",
            options=[
                ("synthetic", "CMAs sintéticas (documentadas)"),
                ("blend", "Blend 50/50 (sintético + histórico)"),
                ("empirical", "Históricos (yfinance)"),
            ],
            format_func=lambda x: x[1],
        )
        st.session_state["cma_source"] = cma_source[0]

        n_sims = st.slider("Simulaciones Monte Carlo", 1000, 10000, 5000, step=1000)
        st.session_state["n_sims"] = n_sims
    else:
        st.session_state["method"] = DEFAULT_METHOD
        st.session_state["cma_source"] = DEFAULT_CMA_SOURCE
        st.session_state["n_sims"] = DEFAULT_N_SIMS

    st.divider()
    st.caption(
        "Las recomendaciones son educativas y no constituyen "
        "asesoramiento financiero personalizado."
    )


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# (Header removido: el tab 'Conocé la plataforma' tiene su propio título)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

# Construcción dinámica de tabs: 'Comparar enfoques' solo aparece en modo experto
_expert = st.session_state.get("expert_mode", False)

if _expert:
    TABS = [
        "Conocé la plataforma",
        "Contame tu situación",
        "Tu perfil de inversor",
        "Tu cartera sugerida",
        "¿Qué pasa si hay crisis?",
        "Tu diagnóstico",
        "Comparar enfoques",
    ]
    (tab_about, tab_conv, tab_profile, tab_portfolio,
     tab_stress, tab_diagnosis, tab_compare) = st.tabs(TABS)
else:
    TABS = [
        "Conocé la plataforma",
        "Contame tu situación",
        "Tu perfil de inversor",
        "Tu cartera sugerida",
        "¿Qué pasa si hay crisis?",
        "Tu diagnóstico",
    ]
    (tab_about, tab_conv, tab_profile, tab_portfolio,
     tab_stress, tab_diagnosis) = st.tabs(TABS)
    tab_compare = None  # placeholder para que el resto del código no rompa


# ---------------------------------------------------------------------------
# TAB 1: Contame tu situación
# ---------------------------------------------------------------------------

EJEMPLO_TEXTO_LIBRE = """\
Vengo invirtiendo hace unos años con CEDEARs y bonos. No me asusta la \
volatilidad si el horizonte es largo, pero me cuesta cuando hay caídas \
fuertes — el año pasado vendí en pánico cuando el mercado bajó 15% y \
después me arrepentí. Mi prioridad es la jubilación.\
"""


def render_conversacion_tab():
    st.header("Contame tu situación")
    st.markdown(
        "Para armar una cartera que tenga sentido para vos, necesito conocerte "
        "un poco. Completá los datos abajo. Cuanto más precisos sean los "
        "números, mejor va a salir el análisis."
    )

    # Banner: aclaración sobre los valores precargados
    st.info(
        "**Los valores que ves precargados son solo ejemplos** para que "
        "veas cómo funciona la plataforma. **Reemplazalos con tus datos reales** "
        "antes de continuar."
    )

    # ---------------------------------------------------------------------
    # Sección 1: Datos personales y financieros
    # ---------------------------------------------------------------------
    st.subheader("Tus datos básicos")

    col_a, col_b = st.columns(2)
    with col_a:
        age = st.number_input(
            "¿Qué edad tenés?",
            min_value=18, max_value=99,
            value=st.session_state.get("input_age", 30),
            step=1, key="input_age",
        )
        income_currency = st.radio(
            "¿En qué moneda manejás tus ingresos y gastos?",
            options=["ARS", "USD"],
            index=1 if st.session_state.get("input_income_currency", "ARS") == "USD" else 0,
            horizontal=True,
            key="input_income_currency",
            help="Si cobrás y gastás en pesos, elegí ARS. Internamente "
                 "convertimos a dólares para calcular tu cartera. "
                 "Tipo de cambio usado: 1.350 ARS/USD.",
        )
        ARS_TO_USD_RATE = 1350.0  # Tipo de cambio fijo (CCL aproximado)

        currency_label = "USD" if income_currency == "USD" else "ARS"
        monthly_income_raw = st.number_input(
            f"¿Cuánto ganás por mes? (en {currency_label})",
            min_value=0.0,
            value=float(st.session_state.get("input_income", 1000.0 if income_currency == "USD" else 1_000_000.0)),
            step=100.0 if income_currency == "USD" else 100_000.0,
            key="input_income",
            help="Ingresos netos, después de impuestos.",
        )
        monthly_expenses_raw = st.number_input(
            f"¿Cuánto gastás por mes? (en {currency_label})",
            min_value=0.0,
            value=float(st.session_state.get("input_expenses", 700.0 if income_currency == "USD" else 700_000.0)),
            step=100.0 if income_currency == "USD" else 100_000.0,
            key="input_expenses",
        )

        # Convertir a USD si es necesario
        if income_currency == "ARS":
            monthly_income = monthly_income_raw / ARS_TO_USD_RATE
            monthly_expenses = monthly_expenses_raw / ARS_TO_USD_RATE
        else:
            monthly_income = monthly_income_raw
            monthly_expenses = monthly_expenses_raw

    with col_b:
        savings_raw = st.number_input(
            f"¿Cuánto tenés ahorrado en total? (en {currency_label})",
            min_value=0.0,
            value=float(st.session_state.get("input_savings", 5000.0 if income_currency == "USD" else 5_000_000.0)),
            step=1000.0 if income_currency == "USD" else 500_000.0,
            key="input_savings",
            help="Suma de todo: cuentas bancarias, plazos fijos, dólares "
                 "guardados, inversiones que ya tenés.",
        )
        if income_currency == "ARS":
            savings = savings_raw / ARS_TO_USD_RATE
        else:
            savings = savings_raw

        # Mostrar conversión a USD para transparencia
        if income_currency == "ARS":
            st.caption(
                f"**Equivalente en USD** (al cambio 1.350): "
                f"ingreso {monthly_income:,.0f} USD/mes · "
                f"gastos {monthly_expenses:,.0f} USD/mes · "
                f"ahorros {savings:,.0f} USD."
            )

        experience_options = {
            "Recién empiezo (nunca invertí o muy poco)": "ninguna",
            "Tengo algo de experiencia (un par de años)": "basica",
            "Soy inversor con experiencia (varios años, varios productos)": "avanzada",
        }
        experience_label = st.selectbox(
            "¿Qué experiencia tenés invirtiendo?",
            options=list(experience_options.keys()),
            index=st.session_state.get("input_experience_idx", 1),
            key="input_experience_label",
        )
        st.session_state["input_experience_idx"] = list(experience_options.keys()).index(experience_label)
        experience_value = experience_options[experience_label]

        risk_options = {
            "Muy precavido — prefiero no perder antes que ganar mucho": RiskLevel.VERY_CONSERVATIVE,
            "Precavido — busco estabilidad, acepto poco riesgo": RiskLevel.CONSERVATIVE,
            "Equilibrado — acepto cierto vaivén por mejor retorno": RiskLevel.MODERATE,
            "Arriesgado — quiero buen retorno, aguanto caídas": RiskLevel.AGGRESSIVE,
            "Muy arriesgado — voy a fondo por máximo retorno": RiskLevel.VERY_AGGRESSIVE,
        }
        risk_label = st.selectbox(
            "¿Cómo te llevás con el riesgo?",
            options=list(risk_options.keys()),
            index=st.session_state.get("input_risk_idx", 2),
            key="input_risk_label",
        )
        st.session_state["input_risk_idx"] = list(risk_options.keys()).index(risk_label)
        risk_value = risk_options[risk_label]

    # ---------------------------------------------------------------------
    # Sección 2: Metas
    # ---------------------------------------------------------------------
    st.divider()
    st.subheader("¿Qué querés lograr?")
    st.caption(
        "Agregá tantas metas como tengas. Para cada una, decime cuánto querés "
        "juntar, en cuántos años, cuánto ya tenés guardado y cuánto vas a aportar "
        "todos los meses."
    )

    if not st.session_state["goals"]:
        st.session_state["goals"] = [
            Goal(
                name="Jubilación", target_amount=300_000,
                currency=Currency.USD, horizon_years=25,
                priority=GoalPriority.ESSENTIAL,
                initial_capital=20_000, monthly_contribution=500,
            ),
        ]

    edited_goals = []
    for i, g in enumerate(st.session_state["goals"]):
        with st.expander(f"Meta: {g.name or f'#{i+1}'}", expanded=(i == 0)):
            cols = st.columns(2)
            with cols[0]:
                name = st.text_input("¿Cómo se llama tu meta?", g.name, key=f"goal_name_{i}")
                target = st.number_input(
                    "¿Cuánta plata querés llegar a tener?",
                    value=float(g.target_amount or 100_000),
                    step=1000.0, key=f"goal_target_{i}",
                )
                horizon = st.number_input(
                    "¿En cuántos años?",
                    value=float(g.horizon_years or 10),
                    min_value=0.5, max_value=50.0, step=0.5,
                    key=f"goal_horizon_{i}",
                )
            with cols[1]:
                currency_label = st.selectbox(
                    "¿En qué moneda?", options=["USD", "ARS"],
                    index=0 if g.currency == Currency.USD else 1,
                    key=f"goal_currency_{i}",
                )
                initial = st.number_input(
                    "¿Cuánto ya tenés guardado para esta meta?",
                    value=float(g.initial_capital or 0),
                    step=1000.0, key=f"goal_initial_{i}",
                )
                monthly = st.number_input(
                    "¿Cuánto vas a aportar todos los meses?",
                    value=float(g.monthly_contribution or 0),
                    step=50.0, key=f"goal_monthly_{i}",
                )
            priority_map = {
                "Esencial (no puede fallar)": GoalPriority.ESSENTIAL,
                "Importante (pero puedo ajustar si hace falta)": GoalPriority.IMPORTANT,
                "Aspiracional (sería lindo pero no es crítico)": GoalPriority.ASPIRATIONAL,
            }
            priority_label = st.selectbox(
                "¿Qué tan importante es para vos?", list(priority_map.keys()),
                index=list(priority_map.values()).index(g.priority)
                if g.priority in priority_map.values() else 1,
                key=f"goal_priority_{i}",
            )
            edited = Goal(
                name=name, target_amount=target,
                currency=Currency(currency_label),
                horizon_years=horizon,
                priority=priority_map[priority_label],
                initial_capital=initial,
                monthly_contribution=monthly,
            )
            edited_goals.append(edited)

    col_g1, col_g2 = st.columns([1, 4])
    with col_g1:
        if st.button("+ Agregar otra meta", use_container_width=True):
            st.session_state["goals"].append(Goal(
                name="Nueva meta", target_amount=50_000,
                currency=Currency.USD, horizon_years=10,
                priority=GoalPriority.IMPORTANT,
            ))
            st.rerun()
    with col_g2:
        if len(st.session_state["goals"]) > 1:
            if st.button("Quitar última meta"):
                st.session_state["goals"].pop()
                st.rerun()

    if edited_goals != st.session_state["goals"]:
        st.session_state["goals"] = edited_goals

    # ---------------------------------------------------------------------
    # Sección 3: Restricciones éticas / religiosas
    # ---------------------------------------------------------------------
    st.divider()
    st.subheader("¿Tenés alguna restricción para invertir?")
    st.markdown(
        "Hay personas que por convicciones religiosas, éticas o personales no "
        "quieren invertir en ciertos sectores o industrias. **Es totalmente "
        "opcional**: si no marcás nada, voy a usar el universo completo de "
        "activos. Si marcás alguna, voy a buscar alternativas que respeten tus "
        "preferencias."
    )

    restriction_options = [
        ("halal",            "Inversión halal (sharia-compliant)",
         "Excluye bancos tradicionales, alcohol, tabaco, juego, cerdo, armas."),
        ("christian",        "Inversión cristiana / católica",
         "Excluye empresas vinculadas a aborto, contracepción, pornografía, armas."),
        ("esg_general",      "Criterios ESG generales",
         "Prefiere empresas con buenas prácticas ambientales, sociales y de gobernanza."),
        ("no_fossil_fuels",  "Sin combustibles fósiles",
         "Excluye exposición significativa a petroleras y carboníferas."),
        ("no_weapons",       "Sin industria armamentística",
         "Excluye fabricantes de armas y contratistas militares."),
        ("no_vice",          "Sin tabaco, alcohol ni juego",
         "Excluye industrias del vicio."),
    ]

    selected_restrictions = []
    for key, label, description in restriction_options:
        col_check, col_desc = st.columns([1, 3])
        with col_check:
            checked = st.checkbox(
                label, value=(key in st.session_state.get("restrictions", [])),
                key=f"restr_{key}",
            )
        with col_desc:
            st.caption(description)
        if checked:
            selected_restrictions.append(key)

    st.session_state["restrictions"] = selected_restrictions

    if selected_restrictions:
        st.info(
            f"Activaste {len(selected_restrictions)} restricción/es. "
            f"El motor va a filtrar el universo de inversiones para que la "
            f"cartera respete tus criterios."
        )

    # ---------------------------------------------------------------------
    # Sección 4: Texto libre opcional
    # ---------------------------------------------------------------------
    st.divider()
    st.subheader("¿Querés contarme algo más? (opcional)")
    st.caption(
        "Contame con tus palabras qué te preocupa, alguna mala experiencia "
        "previa, qué te tienta, cómo te sentiste cuando hubo caídas. **No es "
        "obligatorio** pero ayuda a entenderte mejor y afinar las "
        "recomendaciones."
    )

    with st.expander("Ver un ejemplo de cómo escribirlo"):
        st.markdown(
            "*Este es un ejemplo orientativo de cómo podrías expresarte. "
            "No copies este texto: escribí con tus propias palabras.*"
        )
        st.markdown(f"> {EJEMPLO_TEXTO_LIBRE}")

    user_text = st.text_area(
        "Tus palabras (opcional)",
        value=st.session_state["user_text"],
        height=120,
        placeholder="Escribí acá lo que quieras contarme. Podés dejarlo en blanco si preferís.",
        key="conv_textarea",
        label_visibility="collapsed",
    )

    # ---------------------------------------------------------------------
    # Botón de análisis
    # ---------------------------------------------------------------------
    st.divider()
    if st.button("Analizar mi situación", type="primary", use_container_width=False):
        with st.spinner("Analizando tu situación y armando tu perfil..."):
            st.session_state["user_text"] = user_text

            # Extraer del texto libre si lo hay (para señales conductuales)
            if user_text.strip():
                extractor = RuleBasedExtractor()
                ctx_from_text = extractor.extract(user_text)
                behavioral = ctx_from_text.behavioral
            else:
                behavioral = BehavioralSignals()

            # Construir contexto a partir de los datos estructurados
            from src.models import FinancialContext
            ctx = InvestorContext(
                raw_text=user_text,
                age=int(age),
                goals=edited_goals,
                financial=FinancialContext(
                    monthly_income=monthly_income,
                    monthly_expenses=monthly_expenses,
                    total_savings=savings,
                ),
                behavioral=behavioral,
                self_declared_risk=risk_value,
                investment_experience=experience_value,
                base_currency=Currency.USD,
                restrictions=selected_restrictions,
            )

            st.session_state["investor_context"] = ctx
            st.session_state["risk_profile"] = build_risk_profile(ctx)
            st.session_state["goals"] = edited_goals

        st.success(
            "Listo. Ya analicé tu situación. Pasá a las otras pestañas para "
            "ver tu perfil y la cartera sugerida."
        )


with tab_conv:
    render_conversacion_tab()


# ---------------------------------------------------------------------------
# TAB 2: Tu perfil de inversor
# ---------------------------------------------------------------------------

def render_profile_tab():
    st.header("Tu perfil de inversor")
    ctx = st.session_state.get("investor_context")
    profile = st.session_state.get("risk_profile")

    if ctx is None or profile is None:
        st.info("Primero analizá tu situación en la pestaña **Contame tu situación**.")
        return

    st.markdown(
        "Acá hay algo importante: tu perfil real puede ser distinto del que "
        "vos creés. Por eso miramos **dos cosas** al mismo tiempo:\n\n"
        "- **Cómo te describís a vos mismo** — lo que dijiste sobre tu "
        "tolerancia al riesgo.\n"
        "- **Lo que sugiere cómo escribís y tu situación** — pistas en tu "
        "lenguaje y tu realidad económica.\n\n"
        "Si los dos no coinciden, **uso el más conservador** para protegerte. "
        "Esto es porque cuando declarás más riesgo del que en realidad tolerás, "
        "es muy probable que te asustes y vendas en mal momento si el mercado cae."
    )

    col1, col2 = st.columns([2, 1])
    with col1:
        fig = gauge_risk_profile(
            declared_score=profile.declared.to_score(),
            revealed_score=profile.revealed.to_score(),
            confidence=profile.confidence,
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        risk_translation = {
            "muy_conservador": "Muy precavido",
            "conservador": "Precavido",
            "moderado": "Equilibrado",
            "agresivo": "Arriesgado",
            "muy_agresivo": "Muy arriesgado",
        }
        decl = risk_translation.get(profile.declared.value, profile.declared.value)
        reve = risk_translation.get(profile.revealed.value, profile.revealed.value)
        efec = risk_translation.get(profile.effective.value, profile.effective.value)

        st.markdown(f"""
**Cómo te describís:**
{decl}

**Lo que sugiere tu situación:**
{reve}

**Lo que voy a usar para tu cartera:**
{efec}
*(el más prudente de los dos)*
        """)

    msgs = diagnose_profile(profile)
    if msgs:
        st.divider()
        st.subheader("¿Qué significa esto para vos?")
        for m in msgs:
            if "Discrepancia" in m or "⚠" in m:
                st.warning(m)
            else:
                st.info(m)

    # Las señales conductuales se calculan internamente desde el texto libre
    # y afectan los caps del optimizador, pero NO se muestran al usuario.
    # Solo se exponen dentro del bloque "Modo experto" para revisión académica.

    if st.session_state.get("expert_mode"):
        with st.expander("Detalle técnico (modo experto)"):
            st.markdown(f"""
            **Perfil declarado (auto-reportado):** {profile.declared.value}

            **Perfil revelado (inferido):** {profile.revealed.value}

            **Perfil efectivo (regla de prudencia):** {profile.effective.value}

            **Gap (declarado - revelado):** {profile.gap:+d} en escala 1-5

            **Confianza del análisis:** {profile.confidence:.0%}

            El perfilamiento revelado pondera 4 dimensiones según los pesos
            del modelo: comportamiento conductual (35%), capacidad financiera
            (30%), horizonte de metas (20%), demografía (15%).
            """)

            st.markdown("**Señales conductuales detectadas (texto libre):**")
            sig_df = pd.DataFrame([
                {"Señal": "Aversión a pérdidas",  "Score": ctx.behavioral.loss_aversion_score},
                {"Señal": "FOMO",                  "Score": ctx.behavioral.fomo_score},
                {"Señal": "Sobreconfianza",        "Score": ctx.behavioral.overconfidence_score},
                {"Señal": "Cortoplacismo",         "Score": ctx.behavioral.short_termism_score},
                {"Señal": "Home bias",             "Score": ctx.behavioral.home_bias_score},
                {"Señal": "Anclaje",               "Score": ctx.behavioral.anchoring_score},
            ])
            st.dataframe(
                sig_df.style.format({"Score": "{:.2f}"}),
                use_container_width=True, hide_index=True,
            )
            if ctx.behavioral.detected_phrases:
                st.markdown("**Frases que activaron las señales:**")
                for p in ctx.behavioral.detected_phrases:
                    st.code(p, language=None)
            else:
                st.caption("(No se detectaron frases en el texto libre)")


with tab_profile:
    render_profile_tab()


# ---------------------------------------------------------------------------
# TAB 3: Tu cartera sugerida
# ---------------------------------------------------------------------------

def _build_subportfolio_for_selected_goal():
    ctx = st.session_state.get("investor_context")
    profile = st.session_state.get("risk_profile")
    goals = st.session_state.get("goals") or []
    if ctx is None or profile is None or not goals:
        return None, None

    idx = st.session_state["selected_goal_idx"]
    if idx >= len(goals):
        idx = 0
    goal = goals[idx]

    sub_portfolio, diagnostic = build_subportfolio(
        goal=goal,
        profile=profile,
        signals=ctx.behavioral,
        method=st.session_state["method"],
        cma_source=st.session_state["cma_source"],
        restrictions=ctx.restrictions or [],
    )
    st.session_state["sub_portfolio"] = sub_portfolio
    st.session_state["diagnostic"] = diagnostic
    return sub_portfolio, diagnostic


def render_portfolio_tab():
    st.header("Tu cartera sugerida")
    ctx = st.session_state.get("investor_context")
    profile = st.session_state.get("risk_profile")
    goals = st.session_state.get("goals") or []

    if ctx is None or profile is None:
        st.info("Primero analizá tu situación en la pestaña **Contame tu situación**.")
        return
    if not goals:
        st.warning("No hay metas definidas. Volvé a **Contame tu situación** y agregá al menos una.")
        return

    st.markdown(
        "Para cada una de tus metas armé una cartera distinta. Las metas a "
        "más largo plazo pueden tomar más riesgo (más probabilidad de buenos "
        "rendimientos pero también más vaivenes); las de corto plazo son más "
        "prudentes."
    )

    goal_names = [f"{g.name} — {g.target_amount:,.0f} {g.currency.value} en {g.horizon_years:.0f} años"
                  for g in goals]
    idx = st.selectbox(
        "Elegí qué meta querés ver:",
        options=range(len(goals)),
        format_func=lambda i: goal_names[i],
        index=st.session_state.get("selected_goal_idx", 0),
        key="goal_selector",
    )
    st.session_state["selected_goal_idx"] = idx

    with st.spinner("Armando la mejor combinación de inversiones para tu meta..."):
        sp, diag = _build_subportfolio_for_selected_goal()

    if sp is None:
        return

    st.divider()
    st.subheader("Qué esperar de esta cartera")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric(
            "Crecimiento anual estimado",
            f"{sp.expected_return*100:.1f}%",
            help="Es el retorno promedio que esperamos por encima de la "
                 "inflación de USA. Es una estimación, no una garantía. "
                 "(Técnicamente: retorno esperado real anual)"
        )
    with c2:
        st.metric(
            "Cuánto puede subir o bajar",
            f"±{sp.expected_volatility*100:.1f}%",
            help="Variación típica que vas a ver en un año cualquiera. "
                 "Más alto = más vaivenes. (Técnicamente: volatilidad anual / desvío estándar)"
        )
    with c3:
        st.metric(
            "En un mal año, podrías perder",
            f"hasta {sp.var_95*100:.1f}%",
            help="En 1 de cada 20 años (los peores), la pérdida no debería "
                 "superar este valor. (Técnicamente: Value at Risk al 95%)"
        )
    with c4:
        st.metric(
            "Si pasa lo peor, pérdida promedio",
            f"{sp.cvar_95*100:.1f}%",
            help="En esos peores años (el 5% más feo), cuánto perderías en "
                 "promedio. (Técnicamente: Conditional Value at Risk / Expected Shortfall)"
        )

    st.divider()
    col_left, col_right = st.columns([2, 1])
    with col_left:
        view = st.radio(
            "¿Cómo querés ver la composición?",
            ["Por categoría (más simple)", "Por activo individual (más detallado)"],
            horizontal=True, key="portfolio_view"
        )
        by_class = "categoría" in view
        fig = portfolio_pie(sp.allocations, by="class" if by_class else "ticker")
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.subheader("¿Vas a llegar a tu meta?")
        if sp.success_probability == sp.success_probability:
            fig = success_gauge(sp.success_probability)
            st.plotly_chart(fig, use_container_width=True)
            st.caption(
                "Esta probabilidad surge de simular miles de futuros posibles "
                "con tus aportes y rendimientos típicos. Si es baja, no quiere "
                "decir que no llegues — quiere decir que podemos ajustar la "
                "estrategia. Mirá las advertencias debajo."
            )
        else:
            st.info("No se pudo calcular probabilidad. Revisá los datos de tu meta.")

    st.divider()
    st.subheader("Cada inversión, en detalle")
    detail = pd.DataFrame([
        {
            "Símbolo": a.ticker,
            "Qué es": UNIVERSE[a.ticker].name,
            "Categoría": a.asset_class.replace("_", " "),
            "Moneda": a.currency.value,
            "Peso en tu cartera": f"{a.weight*100:.2f}%",
            "Para qué sirve": a.rationale[:80] + "..." if len(a.rationale) > 80 else a.rationale,
        }
        for a in sorted(sp.allocations, key=lambda x: x.weight, reverse=True)
    ])
    st.dataframe(detail, use_container_width=True, hide_index=True)

    # Mostrar restricciones aplicadas (si las hay)
    restrictions_applied = diag.get("restrictions_applied", []) if diag else []
    restriction_log = diag.get("restriction_log", []) if diag else []
    if restrictions_applied:
        st.divider()
        st.subheader("Restricciones que respeté en tu cartera")
        st.caption(
            "Esta cartera fue armada teniendo en cuenta las restricciones que "
            "marcaste. Acá te explico qué se hizo:"
        )
        for line in restriction_log:
            st.markdown(f"- {line}")

    feasibility_warnings = diag.get("feasibility_warnings", []) if diag else []
    if feasibility_warnings:
        st.divider()
        st.subheader("⚠ Cosas a tener en cuenta sobre tu meta")
        for w in feasibility_warnings:
            if w.startswith("  →"):
                st.markdown(f"- {w.strip()[2:]}")
            else:
                st.warning(w)

    if st.session_state.get("expert_mode"):
        with st.expander("Detalle técnico del optimizador"):
            st.json({
                "Método": st.session_state["method"],
                "Fuente CMAs": diag.get("cma_source") if diag else None,
                "Black-Litterman aplicado": diag.get("used_black_litterman", False) if diag else None,
                "Retorno objetivo (cap por perfil)": diag.get("target_return") if diag else None,
                "Shrinkage de correlación": diag.get("shrinkage_intensity") if diag else None,
                "Fallback": diag.get("fallback") if diag else None,
                "Restricciones": restrictions_applied,
            })


with tab_portfolio:
    render_portfolio_tab()


# ---------------------------------------------------------------------------
# TAB 4: ¿Qué pasa si hay crisis?
# ---------------------------------------------------------------------------

def render_stress_tab():
    st.header("¿Qué pasa si las cosas salen mal?")
    sp = st.session_state.get("sub_portfolio")
    goals = st.session_state.get("goals") or []
    idx = st.session_state.get("selected_goal_idx", 0)

    if sp is None or not goals:
        st.info("Primero armá tu cartera en la pestaña **Tu cartera sugerida**.")
        return

    goal = goals[idx]

    # Sección introductoria: por qué importa esto
    st.markdown(
        "**¿Por qué importa esto?** Las inversiones suben y bajan. "
        "En los últimos 25 años hubo varias crisis grandes "
        "(la del 2008, la de COVID en 2020, los defaults argentinos). "
        "Antes de poner tu plata, vale la pena saber **cuánto podrías "
        "perder en el peor momento** y **cuánto tardarías en recuperarte**. "
        "Acá te lo muestro con datos reales y simulaciones."
    )

    st.markdown(
        f"Vamos a hacer dos cosas con tu cartera para la meta de "
        f"**{goal.name}**:\n\n"
        f"1. **Probarla contra crisis del pasado** (las que realmente pasaron)\n"
        f"2. **Mirar todos los caminos posibles** que podría tomar tu plata "
        f"de acá hasta tu meta"
    )

    if st.button("Ver qué pasaría si las cosas salen mal", type="primary"):
        with st.spinner("Probando tu cartera contra miles de escenarios posibles..."):
            weights = pd.Series({a.ticker: a.weight for a in sp.allocations})
            tickers = list(weights.index)
            mu = expected_returns_vector(tickers)
            cov = covariance_matrix(tickers)
            report = run_stress_test(
                weights=weights, expected_returns=mu, cov=cov,
                initial_capital=goal.initial_capital,
                monthly_contribution=goal.monthly_contribution,
                horizon_years=goal.horizon_years,
                target=goal.target_amount,
                n_sims=st.session_state["n_sims"],
            )
            st.session_state["stress_report"] = report
            ctx = st.session_state["investor_context"]
            profile = st.session_state["risk_profile"]
            diag = st.session_state.get("diagnostic", {})
            st.session_state["explanation"] = explain_recommendation(
                ctx=ctx, profile=profile, sub_portfolio=sp,
                diagnostic=diag, stress_report=report,
            )

    report = st.session_state.get("stress_report")
    if report is None:
        return

    if report.warnings:
        for w in report.warnings:
            st.warning(w)

    # ---------------------------------------------------------------------
    # Parte 1: Crisis históricas
    # ---------------------------------------------------------------------
    st.divider()
    st.subheader("Parte 1: ¿Cuánto perdías si una crisis del pasado se repitiera mañana?")
    st.markdown(
        "Cada barra es una crisis financiera real que ya ocurrió. "
        "El número te dice cuánto valor habría perdido tu cartera **si esa "
        "misma crisis pasara mañana mismo**. Después suelen recuperarse, "
        "pero el camino puede ser largo."
    )
    col1, col2 = st.columns([3, 2])
    with col1:
        fig = stress_scenarios_bars(report.historical_summary)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        df_display = report.historical_summary.copy()
        df_display.columns = [
            "Fecha de la crisis" if c == "Período" else
            "Cuánto perdías" if c == "Pérdida cartera" else
            "Cuánto duró (meses)" if c == "Duración (meses)" else
            "Cuánto tardó en recuperarse (meses)" if c == "Recuperación (meses)" else c
            for c in df_display.columns
        ]
        st.dataframe(
            df_display.style.format({
                "Cuánto perdías": lambda x: f"{x*100:.1f}%",
            }),
            use_container_width=True,
        )

    worst_key = max(report.historical_details,
                    key=lambda k: report.historical_details[k]["portfolio_loss"])
    worst = report.historical_details[worst_key]
    st.divider()
    st.subheader(f"La peor crisis para tu cartera: {worst['scenario_name']}")
    st.caption(worst["description"])
    st.markdown(
        "**¿Qué activos te ayudaron y cuáles te complicaron en esa crisis?** "
        "Las barras rojas son los que más te hicieron perder. "
        "Las verdes son los que amortiguaron la caída."
    )
    contrib_df = get_scenario_contributions(worst)
    fig = scenario_contributions_bars(contrib_df)
    st.plotly_chart(fig, use_container_width=True)

    # ---------------------------------------------------------------------
    # Parte 2: Caminos posibles hacia la meta
    # ---------------------------------------------------------------------
    st.divider()
    st.subheader("Parte 2: Todos los caminos posibles hacia tu meta")
    st.markdown(
        f"Acá miramos miles de futuros posibles que tu plata podría tomar "
        f"de acá a **{goal.horizon_years:.0f} años**. Algunos terminan bien, "
        f"otros no tanto. Lo hacemos de tres formas distintas, cada una con "
        f"un supuesto diferente:"
    )

    st.markdown("""
- **Caso optimista**: asume que el mercado se comporta normal y predecible.
  Todo sale lindo. Útil como referencia, pero **poco realista**.

- **Caso realista**: tiene en cuenta que de vez en cuando hay sustos
  fuertes (no todo es suave como en el caso optimista). Es **más cercano
  a lo que pasa de verdad**.

- **Caso prudente**: asume que en el período de tu inversión va a
  haber al menos una crisis seria. Es el **más conservador** y el que te
  recomiendo mirar con más atención.
    """)

    method_label = st.radio(
        "Elegí qué caso querés ver:",
        options=[
            "Caso optimista",
            "Caso realista",
            "Caso prudente (recomendado)",
        ],
        horizontal=True, key="mc_method_radio",
        index=2,
    )
    method_map = {
        "Caso optimista":              report.mc_normal,
        "Caso realista":               report.mc_tcopula,
        "Caso prudente (recomendado)": report.mc_regime,
    }
    selected = method_map[method_label]

    currency = goal.currency.value
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(
            "Lo más probable que termines teniendo",
            f"{selected.median_terminal:,.0f} {currency}",
            help="La mitad de las simulaciones termina por encima de este "
                 "valor, la otra mitad por debajo."
        )
    with col2:
        st.metric(
            "Lo peor que te podría pasar",
            f"{selected.p5_terminal:,.0f} {currency}",
            help="En 1 de cada 20 simulaciones (las peores), no terminarías "
                 "con menos de este valor."
        )
    with col3:
        st.metric(
            "Probabilidad de llegar a tu meta",
            f"{selected.p_meta_alcanzada*100:.0f}%",
            help="Porcentaje de simulaciones donde llegás o superás tu meta."
        )

    st.markdown(
        "**El abanico de futuros posibles a lo largo del tiempo:** "
        "la línea oscura central es lo más probable, "
        "la zona más oscura es el rango habitual, "
        "la zona más clara son los casos extremos (mejores y peores). "
        "La línea punteada roja es tu meta."
    )
    pcts = get_path_percentiles(selected)
    fig = fan_chart(pcts, target=goal.target_amount,
                    initial_capital=goal.initial_capital)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        "**Distribución de cuánta plata terminás teniendo en miles de simulaciones:**"
    )
    fig = terminal_distribution_hist(selected.terminal_values, target=goal.target_amount)
    st.plotly_chart(fig, use_container_width=True)

    # ---------------------------------------------------------------------
    # Comparación de los 3 casos
    # ---------------------------------------------------------------------
    st.divider()
    st.subheader("¿Cuánto cambia el resultado según qué caso miremos?")
    st.caption(
        "Los tres casos pueden dar resultados muy distintos. El caso prudente "
        "(con crisis) suele ser más conservador. Si llegás a la meta incluso "
        "en el prudente, tu plan es sólido."
    )
    # Renombramos los métodos en el gráfico
    methods_comparison_renamed = report.methods_comparison.copy()
    rename_map = {
        "normal":               "Optimista",
        "t_copula(df=4.0)":     "Realista",
        "regime(p_crisis=0.1)": "Prudente",
    }
    methods_comparison_renamed.index = [
        rename_map.get(idx, idx) for idx in methods_comparison_renamed.index
    ]
    fig = methods_comparison_bars(methods_comparison_renamed)
    st.plotly_chart(fig, use_container_width=True)

    if st.session_state.get("expert_mode"):
        with st.expander("Tabla detallada (modo experto)"):
            st.dataframe(
                report.methods_comparison.style.format({
                    "Mediana terminal":  "{:,.0f}",
                    "Percentil 5%":      "{:,.0f}",
                    "Percentil 95%":     "{:,.0f}",
                    "P(meta alcanzada)": "{:.1%}",
                    "Drawdown medio":    "{:.1%}",
                }),
                use_container_width=True,
            )
            st.caption(
                "Métodos: 'normal' = Monte Carlo gaussiano. "
                "'t_copula' = simulación con cópula t-Student (df=4) para "
                "capturar tail dependence. 'regime' = modelo de régimen "
                "mixto con probabilidad de crisis = 10%/año."
            )

    if hasattr(report.mc_regime, "crises_distribution"):
        with st.expander("¿Cuántas crisis suele haber en el horizonte?"):
            d = report.mc_regime.crises_distribution
            df = pd.DataFrame({
                "Cantidad de crisis": d.index,
                "Simulaciones": d.values,
                "Probabilidad": d.values / d.sum(),
            })
            df["Probabilidad"] = df["Probabilidad"].apply(lambda x: f"{x:.1%}")
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.caption(
                f"En un horizonte de {goal.horizon_years:.0f} años, asumiendo "
                f"que cada año hay un 10% de probabilidad de crisis."
            )

    if st.session_state.get("explanation"):
        st.divider()
        st.success(
            "**¡Listo!** Tu diagnóstico ya está generado. "
            "Andá a la pestaña **Tu diagnóstico** (la siguiente) "
            "para ver el análisis completo y descargarlo en PDF."
        )


with tab_stress:
    render_stress_tab()


# ---------------------------------------------------------------------------
# TAB 5: Comparar enfoques
# ---------------------------------------------------------------------------

def render_compare_tab():
    st.header("Comparar enfoques")
    sp = st.session_state.get("sub_portfolio")
    goals = st.session_state.get("goals") or []
    idx = st.session_state.get("selected_goal_idx", 0)
    profile = st.session_state.get("risk_profile")
    ctx = st.session_state.get("investor_context")

    if sp is None or not goals or profile is None or ctx is None:
        st.info("Primero armá tu cartera en la pestaña **Tu cartera sugerida**.")
        return

    st.markdown(
        "Hay distintas formas matemáticas de armar una cartera. Cada una "
        "prioriza algo distinto. Acá las corremos todas en paralelo para que "
        "veas en qué se diferencian. Esto sirve sobre todo para entender que "
        "**no hay una única respuesta correcta**: cada enfoque tiene su lógica."
    )

    with st.expander("¿Qué hace cada enfoque?"):
        st.markdown("""
- **Black-Litterman + Markowitz** (el que uso por defecto): combina lo que
  el mercado en su conjunto está pagando con algunas vistas del modelo.
  Equilibra retorno esperado y riesgo.

- **Max Sharpe**: busca el mejor retorno posible por cada unidad de riesgo
  asumida. Tiende a concentrar en pocos activos.

- **Mínima volatilidad**: prioriza estabilidad por encima de retorno.
  Útil para perfiles muy precavidos.

- **Risk Parity**: reparte el riesgo de forma pareja entre los activos.
  Cada activo aporta lo mismo al riesgo total.

- **HRP (Hierarchical Risk Parity)**: variante moderna de Risk Parity que
  primero agrupa activos similares y después reparte (López de Prado, 2016).
        """)

    if st.button("Comparar los enfoques", type="primary"):
        goal = goals[idx]
        with st.spinner("Probando cada enfoque..."):
            results = {}
            for method_key, label in [
                ("black_litterman_meanvar", "BL + Markowitz"),
                ("max_sharpe", "Max Sharpe"),
                ("min_vol", "Min Volatility"),
                ("risk_parity", "Risk Parity"),
            ]:
                try:
                    sp_alt, _diag = build_subportfolio(
                        goal=goal, profile=profile, signals=ctx.behavioral,
                        method=method_key,
                        cma_source=st.session_state["cma_source"],
                        restrictions=ctx.restrictions or [],
                    )
                    weights = pd.Series({a.ticker: a.weight for a in sp_alt.allocations})
                    results[label] = {
                        "weights": weights,
                        "expected_return": sp_alt.expected_return,
                        "volatility": sp_alt.expected_volatility,
                        "var_95": sp_alt.var_95,
                        "p_meta": sp_alt.success_probability,
                    }
                except Exception as e:
                    st.error(f"Error en {label}: {e}")

            if HAS_PYPFOPT:
                try:
                    from src.assets.data_loader import generate_synthetic_history
                    weights = pd.Series({a.ticker: a.weight for a in sp.allocations})
                    tickers = list(weights.index)
                    history = generate_synthetic_history(tickers, n_months=120, seed=42)
                    rets = pd.DataFrame({t: history[t].monthly_returns
                                         for t in history}).dropna()
                    w_hrp = pypfopt_hrp(rets)
                    mu = expected_returns_vector(tickers)
                    cov = covariance_matrix(tickers)
                    er = float((mu * w_hrp.reindex(tickers).fillna(0)).sum())
                    vol = float(((w_hrp.reindex(tickers).fillna(0) @ cov.values) *
                                w_hrp.reindex(tickers).fillna(0).values).sum() ** 0.5)
                    results["HRP (López de Prado)"] = {
                        "weights": w_hrp,
                        "expected_return": er,
                        "volatility": vol,
                        "var_95": None, "p_meta": None,
                    }
                except Exception:
                    pass

            st.session_state["compare_results"] = results

    results = st.session_state.get("compare_results")
    if not results:
        return

    st.subheader("¿Qué tan distinto es cada enfoque?")
    table = pd.DataFrame({
        label: {
            "Crecimiento esperado":  r["expected_return"],
            "Cuánto se mueve":       r["volatility"],
            "Eficiencia (Sharpe)":   (r["expected_return"] - 0.005) / r["volatility"]
                                     if r["volatility"] > 0 else 0,
        }
        for label, r in results.items()
    }).T
    st.dataframe(
        table.style.format({
            "Crecimiento esperado": "{:.2%}",
            "Cuánto se mueve":      "{:.2%}",
            "Eficiencia (Sharpe)":  "{:.3f}",
        }),
        use_container_width=True,
    )
    st.caption(
        "La 'Eficiencia' mide cuánto rendimiento extra obtenés por cada "
        "unidad de riesgo. Más alto es mejor."
    )

    st.divider()
    st.subheader("¿Cómo cambia la composición según el enfoque?")
    weights_dict = {label: r["weights"] for label, r in results.items()}
    fig = methods_weights_comparison(weights_dict)
    st.plotly_chart(fig, use_container_width=True)

    if st.session_state.get("expert_mode"):
        with st.expander("Tabla detallada de pesos (modo experto)"):
            pesos_df = pd.DataFrame({
                label: r["weights"] for label, r in results.items()
            }).fillna(0).round(4)
            pesos_df = pesos_df.loc[pesos_df.sum(axis=1).sort_values(ascending=False).index]
            try:
                st.dataframe(
                    pesos_df.style.format("{:.2%}").background_gradient(
                        cmap="Blues", axis=None,
                    ),
                    use_container_width=True,
                )
            except Exception:
                st.dataframe(
                    pesos_df.style.format("{:.2%}"),
                    use_container_width=True,
                )


if tab_compare is not None:
    with tab_compare:
        render_compare_tab()


# ---------------------------------------------------------------------------
# TAB: Tu diagnóstico (siempre visible, antepenúltimo)
# ---------------------------------------------------------------------------

def render_diagnosis_tab():
    st.header("Tu diagnóstico")

    explanation = st.session_state.get("explanation")
    sp = st.session_state.get("sub_portfolio")
    ctx = st.session_state.get("investor_context")
    goals = st.session_state.get("goals") or []
    idx = st.session_state.get("selected_goal_idx", 0)

    if explanation is None or sp is None or ctx is None or not goals:
        st.info(
            "Tu diagnóstico final va a aparecer acá una vez que completes "
            "el análisis. Para generarlo:\n\n"
            "1. Completá tus datos en **Contame tu situación**\n"
            "2. Revisá tu cartera en **Tu cartera sugerida**\n"
            "3. Corré el análisis en **¿Qué pasa si hay crisis?**\n\n"
            "Después volvé acá para ver el diagnóstico completo y descargarlo en PDF."
        )
        return

    goal = goals[idx] if idx < len(goals) else goals[0]

    st.markdown(
        "Este es el resumen final del análisis: qué tipo de inversor sos, "
        "cómo está armada tu cartera, qué se espera de ella y qué podés hacer "
        "para mejorar tus chances. Podés descargarlo en PDF para guardarlo o "
        "compartirlo con un asesor."
    )

    # Botón de descarga PDF
    try:
        from src.explain.pdf_export import generate_diagnosis_pdf
        pdf_bytes = generate_diagnosis_pdf(explanation, ctx, sp, goal)
        st.download_button(
            label="Descargar diagnóstico en PDF",
            data=pdf_bytes,
            file_name=f"diagnostico_{goal.name.replace(' ', '_')}.pdf",
            mime="application/pdf",
            type="primary",
        )
    except Exception as e:
        st.warning(
            f"No pudimos generar el PDF en este momento. Podés ver el "
            f"diagnóstico abajo igual. (Detalle técnico: {e})"
        )

    st.divider()

    # Mostrar todas las secciones del diagnóstico
    for section in explanation.sections:
        level_func = {
            SectionLevel.INFO:     st.info,
            SectionLevel.SUCCESS:  st.success,
            SectionLevel.WARNING:  st.warning,
            SectionLevel.CRITICAL: st.error,
        }[section.level]
        with st.expander(section.title, expanded=section.section_id in ("metrics", "stress")):
            if section.level != SectionLevel.INFO:
                level_func(section.body)
            else:
                st.markdown(section.body)


with tab_diagnosis:
    render_diagnosis_tab()


# ---------------------------------------------------------------------------
# TAB 6: Sobre esta plataforma
# ---------------------------------------------------------------------------

def render_about_tab():
    # CSS para cards y animación fade-in
    st.markdown("""
    <style>
    /* Animación fade-in suave */
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(12px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    .welcome-hero {
        animation: fadeInUp 600ms ease-out 100ms both;
        padding: 0.5rem 0 1rem 0;
    }
    .welcome-subtitle {
        animation: fadeInUp 600ms ease-out 250ms both;
        color: #B8B5AC;
        font-size: 1.05rem;
        line-height: 1.65;
        max-width: 850px;
    }

    /* Grid de cards */
    .diff-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
        gap: 1rem;
        margin: 1rem 0 1.5rem 0;
    }
    .diff-card {
        background: rgba(201, 169, 97, 0.04);
        border: 1px solid rgba(201, 169, 97, 0.25);
        border-left: 3px solid #C9A961;
        border-radius: 6px;
        padding: 1.1rem 1.2rem;
        transition: transform 200ms ease, border-color 200ms ease,
                    background 200ms ease;
    }
    .diff-card:nth-child(1) { animation: fadeInUp 600ms ease-out 400ms both; }
    .diff-card:nth-child(2) { animation: fadeInUp 600ms ease-out 500ms both; }
    .diff-card:nth-child(3) { animation: fadeInUp 600ms ease-out 600ms both; }
    .diff-card:nth-child(4) { animation: fadeInUp 600ms ease-out 700ms both; }
    .diff-card:nth-child(5) { animation: fadeInUp 600ms ease-out 800ms both; }

    .diff-card-title {
        font-family: 'Source Serif 4', Georgia, serif;
        color: #C9A961;
        font-size: 0.95rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 0.7rem;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid rgba(201, 169, 97, 0.2);
    }
    .diff-row {
        display: flex;
        align-items: flex-start;
        gap: 0.55rem;
        margin: 0.5rem 0;
        line-height: 1.5;
    }
    .diff-label {
        color: #8B95A5;
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        white-space: nowrap;
        padding-top: 0.1rem;
        min-width: 50px;
    }
    .diff-other { color: #8B95A5; font-size: 0.92rem; }
    .diff-us    { color: #E8E6E1; font-size: 0.92rem; font-weight: 500; }
    </style>
    """, unsafe_allow_html=True)

    # Hero (título + subtítulo)
    st.markdown(
        '<div class="welcome-hero">'
        '<h1 style="font-size: 2.4rem; line-height: 1.2; margin-bottom: 0.6rem;">'
        'Dá el salto a una gestión profesional.'
        '</h1>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="welcome-subtitle">'
        'Esta plataforma te ayuda a armar una cartera de inversión a tu '
        'medida, en minutos, en base a quién sos, qué querés lograr y qué '
        'te importa. Después te explica con claridad qué esperar — '
        'incluyendo qué pasaría si las cosas salen mal.'
        '</p>',
        unsafe_allow_html=True,
    )

    st.divider()
    st.subheader("¿Qué la hace diferente?")

    cards = [
        {
            "title": "Tu perfil real",
            "other": "5 preguntas rígidas y un perfil estándar.",
            "us":    "Análisis profundo de tu situación y cómo te describís.",
        },
        {
            "title": "Una meta, una cartera",
            "other": "Una sola cartera 'moderada' para todo.",
            "us":    "Una cartera distinta para cada meta tuya.",
        },
        {
            "title": "Sin sorpresas",
            "other": "Solo te muestran el escenario optimista.",
            "us":    "Te mostramos qué pasa si hay una crisis.",
        },
        {
            "title": "Sin caja negra",
            "other": "'Confiá en nosotros' y listo.",
            "us":    "Cada decisión está explicada con palabras claras.",
        },
        {
            "title": "Con tus valores",
            "other": "Ignoran preferencias éticas o religiosas.",
            "us":    "Respetamos restricciones ESG, halal y otras.",
        },
    ]

    cards_html = '<div class="diff-grid">'
    for c in cards:
        cards_html += (
            f'<div class="diff-card">'
            f'<div class="diff-card-title">{c["title"]}</div>'
            f'<div class="diff-row">'
            f'<span class="diff-label">Otros:</span>'
            f'<span class="diff-other">{c["other"]}</span>'
            f'</div>'
            f'<div class="diff-row">'
            f'<span class="diff-label">Acá:</span>'
            f'<span class="diff-us">{c["us"]}</span>'
            f'</div>'
            f'</div>'
        )
    cards_html += '</div>'
    st.markdown(cards_html, unsafe_allow_html=True)

    st.divider()
    st.subheader("Cómo arrancar")
    st.markdown(
        "1. **Contame tu situación** — completá tus datos básicos (edad, "
        "ingresos, ahorros) y agregá tus metas.\n"
        "2. **Mirá tu perfil** — voy a mostrarte qué tipo de inversor sos, "
        "según lo que me contaste.\n"
        "3. **Conocé tu cartera** — vas a ver una recomendación distinta "
        "para cada meta tuya.\n"
        "4. **Probá qué pasa si hay crisis** — antes de invertir vale la pena "
        "saber qué podría salir mal."
    )

    st.divider()
    col_btn, col_msg = st.columns([1, 2])
    with col_btn:
        start_clicked = st.button(
            "Empezar ahora →",
            type="primary",
            use_container_width=True,
        )
    with col_msg:
        if start_clicked:
            st.success(
                "¡Listo! Andá a la pestaña **Contame tu situación** "
                "(la siguiente arriba) para empezar."
            )

    if st.session_state.get("expert_mode"):
        st.divider()
        st.subheader("Marco teórico (modo experto)")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            **Asset allocation:**
            - Markowitz (1952), *Portfolio Selection*
            - Black & Litterman (1992), *Global Portfolio Optimization*
            - Ledoit & Wolf (2004), shrinkage de covarianza
            - Brunel (2015), *Goals-Based Wealth Management*
            - López de Prado (2016), Hierarchical Risk Parity
            """)
        with col2:
            st.markdown("""
            **Behavioral finance:**
            - Kahneman & Tversky (1979), *Prospect Theory*
            - Shefrin & Statman (2000), *Behavioral Portfolio Theory*

            **Risk management:**
            - Rockafellar & Uryasev (2000), CVaR
            - Demarta & McNeil (2005), t-copulas
            """)

        st.subheader("Limitaciones conocidas")
        st.markdown("""
        - **Capital Market Assumptions sintéticas** por defecto: estimaciones forward-looking documentadas.
        - **Universo limitado**: 21 activos representativos (incluye alternativas ESG y halal).
        - **Proxies para activos AR**: EMB y ARGT cuando no hay datos limpios. Para producción habría que integrar APIs de IOL/Cocos.
        - **Stress test**: shocks por escenario son estimaciones puntuales, no series temporales.
        - **Validación**: matemática (vs PyPortfolioOpt) pero no out-of-sample empírica.
        """)

    st.divider()
    st.caption(
        "⚠ Esta herramienta es educativa. Las recomendaciones son generadas "
        "por un modelo cuantitativo y no constituyen asesoramiento financiero "
        "personalizado. Antes de invertir, consultá con un asesor matriculado, "
        "especialmente para activos argentinos donde el riesgo regulatorio y "
        "de reestructuración es alto."
    )


with tab_about:
    render_about_tab()
