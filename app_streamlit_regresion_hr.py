# -*- coding: utf-8 -*-
# Streamlit — Modelos de Regresión RRHH (Experiencia/Salario y Satisfacción/Salario)
# Ejecuta: streamlit run app_streamlit_regresion_hr.py
# Requisitos: streamlit pandas scikit-learn plotly numpy

from __future__ import annotations
import io
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.io as pio
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ----------------------------
# Configuración inicial
# ----------------------------
st.set_page_config(page_title="RRHH — Regresiones (Experiencia/Satisfacción → Salario)", layout="wide")
pio.templates.default = "plotly_white"

DEFAULT_FILE = "Tabla_RRHH_Experiencia_Salario.csv"
TARGET_COL = "Salario"
COL_X1 = "Años de Experiencia"
COL_X2 = "Satisfacción Laboral"

# ----------------------------
# Utilidades
# ----------------------------
@st.cache_data
def load_csv(uploaded) -> pd.DataFrame:
    if uploaded is None:
        return pd.read_csv(DEFAULT_FILE)
    return pd.read_csv(uploaded)


def fit_lr(x: pd.DataFrame, y: pd.Series) -> Tuple[LinearRegression, pd.Series, dict]:
    model = LinearRegression()
    model.fit(x, y)
    y_pred = pd.Series(model.predict(x), index=y.index, name="Salario Predicho")
    mse = mean_squared_error(y, y_pred)
    rmse = mse ** 0.5
    r2 = r2_score(y, y_pred)

    metrics = {
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "Intercepto": float(model.intercept_),
        "Coeficientes": {col: float(c) for col, c in zip(x.columns, model.coef_)}
    }
    return model, y_pred, metrics


def style_metric(label: str, value: str, delta: Optional[str] = None):
    c = st.container()
    c.metric(label, value, delta=delta)

# ----------------------------
# Sidebar — Carga y opciones
# ----------------------------
with st.sidebar:
    st.header("Datos")
    up = st.file_uploader("CSV (opcional)", type=["csv"])  # Debe contener columnas compatibles
    st.caption(
        f"Columnas esperadas: **{COL_X1}**, **{COL_X2}**, **{TARGET_COL}**.\nSi falta alguna, las pestañas relacionadas se deshabilitan."
    )
    show_pairplot_hint = st.checkbox("Añadir nube de puntos con línea de regresión", value=True)

# ----------------------------
# Carga de datos
# ----------------------------
df = load_csv(up)

# Conversión segura de columnas
for c in [COL_X1, COL_X2, TARGET_COL]:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

# Drop de filas sin target
if TARGET_COL in df.columns:
    df = df.dropna(subset=[TARGET_COL])

st.title("📈 RRHH — Regresiones para predicción de salario")
st.caption("Comparación de modelos lineales a partir de **Años de Experiencia** y **Satisfacción Laboral**.")

# ----------------------------
# Tabs
# ----------------------------
TAB1, TAB2, TAB3 = st.tabs([
    "🔹 Regresión simple: Experiencia → Salario",
    "🔹 Regresión simple: Satisfacción → Salario",
    "🟣 Regresión múltiple"
])

# ----------------------------
# TAB 1 — Experiencia → Salario
# ----------------------------
with TAB1:
    st.subheader("Regresión lineal simple (Experiencia → Salario)")
    if all(col in df.columns for col in [COL_X1, TARGET_COL]):
        x = df[[COL_X1]].dropna()
        y = df.loc[x.index, TARGET_COL]

        model, y_pred, m = fit_lr(x, y)

        c1, c2, c3 = st.columns(3)
        c1.metric("Pendiente (m)", f"{m['Coeficientes'][COL_X1]:.4f}")
        c2.metric("Intercepto (b)", f"{m['Intercepto']:.2f}")
        c3.metric("R²", f"{m['R2']:.4f}")

        # Gráfico
        if show_pairplot_hint:
            fig = px.scatter(x=x[COL_X1], y=y, labels={"x": COL_X1, "y": TARGET_COL}, title="Ajuste lineal")
            fig.add_traces(px.line(x=x[COL_X1], y=y_pred).data)
            st.plotly_chart(fig, use_container_width=True)

        # Tabla comparativa
        comp = pd.DataFrame({COL_X1: x[COL_X1], "Salario Real": y, "Salario Predicho": y_pred})
        comp["Error (Real - Pred)"] = comp["Salario Real"] - comp["Salario Predicho"]
        st.dataframe(comp, use_container_width=True)

        st.download_button("Descargar comparación (CSV)", comp.to_csv(index=False), file_name="comparacion_experiencia.csv")

        st.markdown("---")
        st.markdown("**Predicción puntual / What-if**")
        years = st.number_input(COL_X1, min_value=0.0, step=0.5, value=float(np.nanmean(df[COL_X1])) if df[COL_X1].notna().any() else 0.0)
        if st.button("Calcular salario esperado", key="pred_exp"):
            pred_val = float(model.predict(pd.DataFrame({COL_X1: [years]}))[0])
            st.success(f"Salario predicho: **{pred_val:,.2f}**")
    else:
        st.info(f"Falta la columna **{COL_X1}** o **{TARGET_COL}** en el CSV.")

# ----------------------------
# TAB 2 — Satisfacción → Salario
# ----------------------------
with TAB2:
    st.subheader("Regresión lineal simple (Satisfacción → Salario)")
    if all(col in df.columns for col in [COL_X2, TARGET_COL]):
        x = df[[COL_X2]].dropna()
        y = df.loc[x.index, TARGET_COL]

        model, y_pred, m = fit_lr(x, y)

        c1, c2, c3 = st.columns(3)
        c1.metric("Pendiente (m)", f"{m['Coeficientes'][COL_X2]:.4f}")
        c2.metric("Intercepto (b)", f"{m['Intercepto']:.2f}")
        c3.metric("R²", f"{m['R2']:.4f}")

        if show_pairplot_hint:
            fig = px.scatter(x=x[COL_X2], y=y, labels={"x": COL_X2, "y": TARGET_COL}, title="Ajuste lineal")
            fig.add_traces(px.line(x=x[COL_X2], y=y_pred).data)
            st.plotly_chart(fig, use_container_width=True)

        comp = pd.DataFrame({COL_X2: x[COL_X2], "Salario Real": y, "Salario Predicho": y_pred})
        comp["Error (Real - Pred)"] = comp["Salario Real"] - comp["Salario Predicho"]
        st.dataframe(comp, use_container_width=True)
        st.download_button("Descargar comparación (CSV)", comp.to_csv(index=False), file_name="comparacion_satisfaccion.csv")

        st.markdown("---")
        st.markdown("**Predicción puntual / What-if**")
        sat = st.number_input(COL_X2, min_value=0.0, step=0.1, value=float(np.nanmean(df[COL_X2])) if df[COL_X2].notna().any() else 0.0)
        if st.button("Calcular salario esperado", key="pred_sat"):
            pred_val = float(model.predict(pd.DataFrame({COL_X2: [sat]}))[0])
            st.success(f"Salario predicho: **{pred_val:,.2f}**")
    else:
        st.info(f"Falta la columna **{COL_X2}** o **{TARGET_COL}** en el CSV.")

# ----------------------------
# TAB 3 — Regresión múltiple
# ----------------------------
with TAB3:
    st.subheader("Regresión lineal múltiple (Experiencia + Satisfacción → Salario)")
    needed = [COL_X1, COL_X2, TARGET_COL]
    if all(col in df.columns for col in needed):
        x = df[[COL_X1, COL_X2]].dropna()
        y = df.loc[x.index, TARGET_COL]

        model, y_pred, m = fit_lr(x, y)

        c1, c2, c3 = st.columns(3)
        c1.metric("Coef. Experiencia", f"{m['Coeficientes'][COL_X1]:.4f}")
        c2.metric("Coef. Satisfacción", f"{m['Coeficientes'][COL_X2]:.4f}")
        c3.metric("R²", f"{m['R2']:.4f}")
        st.metric("Intercepto (b)", f"{m['Intercepto']:.2f}")

        comp = pd.DataFrame({
            COL_X1: x[COL_X1],
            COL_X2: x[COL_X2],
            "Salario Real": y,
            "Salario Predicho": y_pred,
        })
        comp["Error (Real - Pred)"] = comp["Salario Real"] - comp["Salario Predicho"]
        st.dataframe(comp, use_container_width=True)
        st.download_button("Descargar comparación (CSV)", comp.to_csv(index=False), file_name="comparacion_multiple.csv")

        st.markdown("---")
        st.markdown("**Predicción puntual / What-if**")
        cA, cB = st.columns(2)
        years = cA.number_input(COL_X1, min_value=0.0, step=0.5, value=float(np.nanmean(df[COL_X1])) if df[COL_X1].notna().any() else 0.0, key="m_years")
        sat   = cB.number_input(COL_X2, min_value=0.0, step=0.1, value=float(np.nanmean(df[COL_X2])) if df[COL_X2].notna().any() else 0.0, key="m_sat")
        if st.button("Calcular salario esperado", key="pred_multi"):
            pred_val = float(model.predict(pd.DataFrame({COL_X1: [years], COL_X2: [sat]}))[0])
            st.success(f"Salario predicho (múltiple): **{pred_val:,.2f}**")
    else:
        faltan = [c for c in needed if c not in df.columns]
        st.info(f"Faltan columnas para la múltiple: {faltan}")

# ----------------------------
# Notas
# ----------------------------
st.caption(
    "• Este tablero replica la lógica del cuaderno original en una app Streamlit. "
    "• Usa regresión lineal (simple y múltiple), muestra métricas (MSE, RMSE, R²) y permite predicción puntual. "
    "• Compatible con un CSV externo que tenga las columnas indicadas."
)
