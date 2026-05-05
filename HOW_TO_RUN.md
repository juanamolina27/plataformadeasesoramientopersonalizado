# Guía de uso del motor

## Correr local

Necesitás Python 3.10+ instalado.

### 1. Clonar / descargar el proyecto

Si descargaste el zip, descomprimilo. Si está en GitHub:
```bash
git clone <tu-repo>
cd motor_asesoramiento
```

### 2. Crear un entorno virtual (recomendado)

```bash
python -m venv venv
source venv/bin/activate     # Linux/Mac
# venv\Scripts\activate       # Windows
```

### 3. Instalar dependencias

```bash
pip install -r requirements.txt
```

### 4. Correr la app

```bash
streamlit run app.py
```

Te abre el navegador en `http://localhost:8501`.

### 5. Correr los demos por separado (sin web)

```bash
python demo.py             # NLP + perfilamiento
python demo_allocation.py  # NLP + perfilamiento + asset allocation
python demo_stress.py      # Stress testing sobre cartera
python demo_full.py        # Pipeline completo NLP → Explicación
python validate.py         # Validación cruzada con PyPortfolioOpt
```

---

## Deploy a Streamlit Cloud (gratuito)

### 1. Crear repo en GitHub

```bash
cd motor_asesoramiento
git init
git add .
git commit -m "Motor de asesoramiento - tesis"
git branch -M main
git remote add origin https://github.com/<tu-usuario>/motor_asesoramiento.git
git push -u origin main
```

El repo tiene que ser **público** para Streamlit Cloud gratuito.
(Si lo querés privado, Streamlit Cloud ofrece un plan pago.)

### 2. Crear cuenta en Streamlit Cloud

Andá a https://share.streamlit.io y registrate con la misma cuenta de GitHub.

### 3. Conectar el repo

Botón "New app" → seleccioná tu repo, branch `main`, archivo `app.py`.
Click "Deploy". Tarda 2-5 minutos la primera vez.

### 4. Compartir la URL

Te queda algo del estilo `https://<tu-usuario>-motor-asesoramiento.streamlit.app`.
Esa URL la metés en la portada de la tesis o se la pasás al jurado.

---

## Estructura del proyecto

```
motor_asesoramiento/
├── app.py                       # ← App Streamlit (entrada principal)
├── requirements.txt             # ← Dependencias para deploy
├── README.md                    # ← Marco teórico para la tesis
├── HOW_TO_RUN.md                # ← Esta guía
│
├── .streamlit/
│   └── config.toml              # ← Tema visual de la app
│
├── src/
│   ├── models.py                # Estructuras de datos (Goal, Profile, etc.)
│   ├── nlp/
│   │   └── extractor.py         # NLP: rule-based + LLM
│   ├── profiling/
│   │   └── risk_profile.py      # Perfil dual declarado/revelado
│   ├── assets/
│   │   ├── universe.py          # 15 activos con CMAs documentadas
│   │   └── data_loader.py       # yfinance + caché + CMAs empíricas
│   ├── allocation/
│   │   ├── optimizers.py        # Markowitz, Min-Vol, Max-Sharpe, RP, CVaR
│   │   ├── estimators.py        # Ledoit-Wolf + Black-Litterman
│   │   ├── policy.py            # Cerebro: traduce perfil + meta en cartera
│   │   └── pypfopt_wrapper.py   # Validación cruzada con PyPortfolioOpt
│   ├── backtest/
│   │   ├── scenarios.py         # 5 escenarios históricos
│   │   ├── simulator.py         # Monte Carlo (normal, t-cópula, régimen)
│   │   └── stress_test.py       # Orquestador
│   └── explain/
│       ├── types.py             # Estructuras Explanation
│       ├── template_explainer.py  # Generador determinista
│       ├── llm_explainer.py     # Naturalización opcional con LLM
│       └── visualizations.py    # Gráficos Plotly
│
├── demo.py                      # Demos por módulo
├── demo_allocation.py
├── demo_stress.py
├── demo_full.py                 # Pipeline completo
└── validate.py                  # Tests de validación
```

---

## Cómo se usa la app (orden recomendado)

1. **Conversación**: pegás o escribís tu situación en lenguaje natural y pulsás "Analizar".
2. **Perfil**: revisás el perfil dual y las señales conductuales detectadas.
3. **Cartera**: el sistema optimiza una sub-cartera por cada meta. Mirás composición y métricas.
4. **Stress test**: corrés escenarios históricos + Monte Carlo y leés la explicación generada.
5. **Comparación**: ves cómo cambian los pesos según el método de optimización.
6. **Sobre el modelo**: lectura para el jurado / lectores curiosos.

---

## Configuraciones útiles (sidebar)

- **Método de optimización**: cambia el algoritmo. BL+Markowitz es el default.
- **Fuente de retornos**: sintético, histórico (yfinance) o blend.
- **Simulaciones Monte Carlo**: más sims = más precisión, menos velocidad.

---

## Solución a problemas comunes

**"No se puede importar yfinance"**: instalá las dependencias con `pip install -r requirements.txt`.

**"yfinance no descarga"**: probá ejecutar primero localmente para que se cachee. Si tu red bloquea Yahoo, usá CMAs sintéticas en el sidebar.

**App muy lenta en Streamlit Cloud**: bajá el slider de simulaciones a 2000.

**Quiero usar el LLM explainer**: configurá la variable `ANTHROPIC_API_KEY` en Streamlit Cloud (Settings → Secrets).
