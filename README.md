# Motor de Asesoramiento y Asset Allocation con NLP

**Proyecto de tesis** — Sistema de asesoramiento financiero que interpreta lenguaje natural, infiere perfil de riesgo (declarado y revelado), y construye carteras orientadas a metas con stress testing y explicabilidad.

---

## 1. Problema

Los robo-advisors y motores de asesoramiento tradicionales presentan cuatro limitaciones estructurales:

1. **Perfilamiento estadístico, no contextual.** Cuestionarios cerrados de 8–12 preguntas asignan al inversor a una caja (conservador / moderado / agresivo). La tolerancia al riesgo *declarada* en un entorno controlado difiere sistemáticamente de la tolerancia *revelada* bajo estrés (Kahneman & Tversky, 1979; Barberis, 2013).

2. **Optimización desalineada con el objetivo del inversor.** Los modelos clásicos (Markowitz, 1952) optimizan media-varianza sobre un único portafolio agregado. El inversor real piensa en metas concretas con horizontes distintos (Shefrin & Statman, 2000 — *Behavioral Portfolio Theory*).

3. **Correlaciones inestables.** El asset allocation tradicional asume matrices de covarianza estables. En crisis (2008, 2020) las correlaciones convergen a 1 y la diversificación falla justo cuando más se necesita (Longin & Solnik, 2001).

4. **Caja negra.** El output ("60/30/10") no se acompaña de una explicación que el inversor sin experiencia pueda procesar y usar para sostener la estrategia bajo volatilidad.

## 2. Propuesta

Un motor que combina:

- **NLP conversacional** para extracción de metas, horizontes y señales conductuales en lugar de cuestionario cerrado.
- **Perfilamiento dual**: riesgo declarado (autoreporte) vs. riesgo revelado (inferido del lenguaje y decisiones hipotéticas). Mide el gap.
- **Goals-Based Asset Allocation** (Brunel, 2015): una sub-cartera por meta con su propio horizonte y tolerancia.
- **Optimización robusta**: Markowitz + Black-Litterman + shrinkage de Ledoit-Wolf en la matriz de covarianza, con stress testing sobre escenarios históricos y sintéticos.
- **Explicabilidad**: cada recomendación trae justificación en lenguaje natural, escenarios contrafactuales y rol de cada activo.

## 3. Arquitectura

```
┌─────────────────────────────────────────────────────────────────┐
│                      Capa de Interacción                         │
│   Conversación libre  ─►  Extracción NLP de metas/contexto      │
└────────────────────────────┬────────────────────────────────────┘
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Módulo de Perfilamiento                       │
│   Riesgo declarado ──┐                                           │
│                      ├──►  Perfil dual + gap conductual          │
│   Riesgo revelado ───┘                                           │
└────────────────────────────┬────────────────────────────────────┘
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                  Módulo de Asset Allocation                      │
│   Por cada meta:                                                 │
│     ├─ Selección de universo (AR + Internacional)                │
│     ├─ Estimación robusta de retornos y covarianzas              │
│     ├─ Optimización (Markowitz / Black-Litterman / Risk Parity)  │
│     └─ Restricciones (liquidez, regulatorias, monedas)           │
└────────────────────────────┬────────────────────────────────────┘
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                   Módulo de Stress Testing                       │
│   Escenarios: 2008, 2020 COVID, 2018 AR, estanflación,           │
│   tail risk sintético (Monte Carlo con cópulas)                  │
└────────────────────────────┬────────────────────────────────────┘
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Módulo de Explicabilidad                      │
│   - Rol de cada activo en la cartera                             │
│   - Comportamiento esperado en cada escenario                    │
│   - Señales a monitorear                                         │
│   - Riesgos no cubiertos                                         │
└─────────────────────────────────────────────────────────────────┘
```

## 4. Universo de activos

**Argentina:**
- Acciones líderes (Merval / S&P Merval)
- CEDEARs (acceso a equity internacional en pesos)
- Bonos soberanos en USD (GD30, GD35, GD38, GD41, GD46, AL30…)
- Bonos corporativos / ONs
- FCIs (money market, renta fija, renta mixta)
- Letras del Tesoro / instrumentos en pesos (LECAPs, BONCER)

**Internacional:**
- ETFs de equity (VTI, VXUS, EEM, sectoriales)
- ETFs de renta fija (BND, TLT, EMB, HYG)
- Oro / commodities (GLD, DBC)
- REITs (VNQ)
- Cripto (opcional, BTC/ETH como satélite)

## 5. Stack técnico

- **Python 3.11+**
- **NLP**: spaCy (es), transformers (HuggingFace) para embeddings y zero-shot classification, opcionalmente la API de Anthropic para extracción estructurada
- **Datos financieros**: yfinance, pandas-datareader, APIs de BYMA / IOL / Cocos para activos AR
- **Optimización**: PyPortfolioOpt, cvxpy, scipy.optimize
- **Backtesting**: vectorbt o backtrader
- **Frontend (opcional)**: Streamlit para demo de tesis

## 6. Estructura del repositorio

```
motor_asesoramiento/
├── src/
│   ├── nlp/           # Extracción de metas y señales del texto del usuario
│   ├── profiling/     # Perfilamiento dual (declarado vs revelado)
│   ├── assets/        # Universo de activos, datos, retornos
│   ├── allocation/    # Optimización de carteras
│   ├── backtest/      # Backtest y stress testing
│   └── explain/       # Generación de explicaciones
├── data/              # Datos descargados (precios, fundamentals)
├── tests/             # Unit tests
├── notebooks/         # Análisis exploratorio y figuras para la tesis
└── docs/              # Documentación extendida del marco teórico
```

## 7. Referencias clave para el marco teórico

- Markowitz, H. (1952). *Portfolio Selection*. Journal of Finance.
- Black, F., & Litterman, R. (1992). *Global Portfolio Optimization*. Financial Analysts Journal.
- Kahneman, D., & Tversky, A. (1979). *Prospect Theory*. Econometrica.
- Shefrin, H., & Statman, M. (2000). *Behavioral Portfolio Theory*. JFQA.
- Brunel, J. (2015). *Goals-Based Wealth Management*.
- Ledoit, O., & Wolf, M. (2004). *Honey, I Shrunk the Sample Covariance Matrix*.
- Longin, F., & Solnik, B. (2001). *Extreme Correlation of International Equity Markets*.
- Das, S., Markowitz, H., Scheid, J., & Statman, M. (2010). *Portfolio Optimization with Mental Accounts*.

## 8. Roadmap de implementación

- [x] Estructura del proyecto y marco teórico
- [ ] **Módulo NLP**: parser conversacional de metas y señales conductuales
- [ ] **Módulo Profiling**: cálculo de perfil dual + detección de gap
- [ ] **Módulo Assets**: ingesta de datos AR + internacional
- [ ] **Módulo Allocation**: optimización con shrinkage + Black-Litterman
- [ ] **Módulo Backtest**: stress testing con escenarios históricos
- [ ] **Módulo Explain**: generador de narrativa
- [ ] **Demo Streamlit** integradora
- [ ] **Validación empírica**: comparación con robo-advisors locales y benchmarks
