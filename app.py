"""
ACA 1 - Aprendizaje Automático y Redes Neuronales (CUN)
App de Streamlit: predicción de clientes insatisfechos en Olist.

Secciones:
  1. Contexto              -> el problema de negocio y los resultados clave
  2. Exploración           -> gráficas interactivas sobre una muestra de 5.000 pedidos
  3. Comparación           -> métricas de los 3 modelos y umbral óptimo por costo
  4. Simulador             -> ingresas un pedido y los 3 modelos predicen en tiempo real
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# ----------------------------------------------------------------------------
# Configuración general
# ----------------------------------------------------------------------------
BASE = Path(__file__).parent
CARPETA_MODELOS = BASE / "modelos"
CARPETA_FIGURAS = BASE / "figuras"

st.set_page_config(
    page_title="Clientes insatisfechos · Olist",
    page_icon="📦",
    layout="wide",
)

# Resultados obtenidos en el notebook con el dataset completo (no con la muestra)
N_PEDIDOS = 95_822
PCT_INSATISFECHOS = 12.8
AHORRO_PCT = 28
AHORRO_REALES = 33_790

NOMBRES_MODELOS = ["Regresión Logística", "XGBoost", "Red Neuronal MLP"]
COLORES = {
    "Regresión Logística": "#2E86AB",
    "XGBoost": "#D1495B",
    "Red Neuronal MLP": "#6A4C93",
}
DIAS_SEMANA = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]
MESES = ["Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio", "Julio",
         "Agosto", "Septiembre", "Octubre", "Noviembre", "Diciembre"]


# ----------------------------------------------------------------------------
# Carga de modelos y datos (se hace UNA sola vez gracias al caché)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Cargando los 3 modelos...")
def cargar_modelos():
    from tensorflow import keras  # se importa aquí porque tarda en cargar

    return {
        "lr": joblib.load(CARPETA_MODELOS / "modelo_lr.joblib"),
        "xgb": joblib.load(CARPETA_MODELOS / "modelo_xgb.joblib"),
        "prep_mlp": joblib.load(CARPETA_MODELOS / "preprocesador_mlp.joblib"),
        "mlp": keras.models.load_model(str(CARPETA_MODELOS / "modelo_mlp.keras")),
    }


@st.cache_data
def cargar_datos():
    muestra = pd.read_csv(CARPETA_MODELOS / "muestra_app.csv")
    metricas = pd.read_csv(CARPETA_MODELOS / "metricas.csv", index_col=0)
    umbrales = json.loads((CARPETA_MODELOS / "umbrales.json").read_text(encoding="utf-8"))
    variables = json.loads((CARPETA_MODELOS / "variables.json").read_text(encoding="utf-8"))
    return muestra, metricas, umbrales, variables


def predecir(modelos, fila):
    """Devuelve la probabilidad de insatisfacción según cada modelo."""
    x_mlp = modelos["prep_mlp"].transform(fila).astype("float32")
    return {
        "Regresión Logística": float(modelos["lr"].predict_proba(fila)[0, 1]),
        "XGBoost": float(modelos["xgb"].predict_proba(fila)[0, 1]),
        "Red Neuronal MLP": float(modelos["mlp"].predict(x_mlp, verbose=0)[0, 0]),
    }


muestra, metricas, umbrales, variables = cargar_datos()
medianas = muestra.median(numeric_only=True)
PROMEDIO_MUESTRA = muestra["insatisfecho"].mean() * 100

# ----------------------------------------------------------------------------
# Barra lateral
# ----------------------------------------------------------------------------
with st.sidebar:
    st.title("📦 Olist · Satisfacción")
    st.markdown(
        "**ACA 1 — Aprendizaje Automático y Redes Neuronales**  \n"
        "Especialización en Inteligencia Artificial · CUN  \n"
        "Docente: Hamilton Rivera Flor"
    )
    st.divider()
    st.markdown("**Integrantes**")
    st.markdown(
        "- Adriana Marcela Guaman Rincon\n"
        "- Miguel Andrés Hernández Lizarazo\n"
        "- Alejandro Hurtado Benavides\n"
        "- Diego Alejandro Morales Campos\n"
        "- Ivan Felipe Ruiz Davila"
    )
    st.divider()
    st.markdown("**Enlaces**")
    st.markdown(
        "- [Repositorio en GitHub](https://github.com/MiguelAndre/aca1-olist-ml)\n"
        "- [Video de sustentación](https://youtu.be/wPLlDK0mL1I)"
    )
    st.caption("Dataset: Brazilian E-Commerce Public Dataset by Olist (Kaggle).")

# ----------------------------------------------------------------------------
# Pestañas
# ----------------------------------------------------------------------------
st.title("¿Quedará insatisfecho el cliente?")
st.caption("Predicción de reseñas negativas (1–2 estrellas) en el momento de la entrega del pedido.")

tab_contexto, tab_exploracion, tab_comparacion, tab_simulador = st.tabs(
    ["🏠 Contexto", "📊 Exploración", "🏆 Comparación de modelos", "🔮 Simulador"]
)

# ============================================================================
# 1. CONTEXTO
# ============================================================================
with tab_contexto:
    st.header("El problema de negocio")
    st.markdown(
        "Olist es un marketplace brasileño. Cuando un cliente queda insatisfecho deja una reseña "
        "negativa que afecta la reputación de los vendedores y la probabilidad de que vuelva a comprar.\n\n"
        "**Pregunta:** ¿podemos predecir, en el momento en que se entrega un pedido, si el cliente "
        "dejará una reseña de 1 o 2 estrellas, para que el equipo de servicio al cliente actúe antes?"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pedidos analizados", f"{N_PEDIDOS:,}".replace(",", "."))
    c2.metric("Clientes insatisfechos", f"{PCT_INSATISFECHOS}%".replace(".", ","))
    roc_xgb = metricas.loc["XGBoost", "ROC-AUC"] if "XGBoost" in metricas.index else float("nan")
    c3.metric("Mejor modelo: XGBoost", f"ROC-AUC {roc_xgb:.3f}".replace(".", ","))
    c4.metric("Ahorro estimado", f"{AHORRO_PCT}%", help="Frente a no hacer nada, con costos supuestos de "
              "R$10 por contacto y R$50 por cliente insatisfecho no contactado.")

    st.subheader("¿Cómo lo resolvimos?")
    st.markdown(
        "1. **Integración de datos:** 9 tablas de Olist (pedidos, clientes, productos, vendedores, pagos, "
        "reseñas y geolocalización) unidas en una tabla de un pedido por fila.\n"
        "2. **Ingeniería de variables:** días de retraso, distancia vendedor–cliente (Haversine), "
        "número de productos, flete, entre otras (25 variables).\n"
        "3. **Modelado:** se entrenaron y compararon **Regresión Logística**, **XGBoost** y una "
        "**Red Neuronal MLP**, con validación cruzada y manejo del desbalance de clases.\n"
        "4. **Evaluación:** ROC-AUC, PR-AUC, F1 y un **umbral óptimo según el costo para el negocio**.\n"
        "5. **Despliegue:** esta app permite simular pedidos y ver la predicción de los 3 modelos."
    )
    st.info(
        "💡 **Hallazgo principal:** cuando el pedido llega tarde, más de la mitad de los clientes deja "
        "una reseña negativa. Con más de 5 días de retraso, la insatisfacción llega al 77–79%, "
        "frente a un 9–11% cuando el pedido llega a tiempo."
    )

# ============================================================================
# 2. EXPLORACIÓN
# ============================================================================
with tab_exploracion:
    st.header("Exploración de los datos")
    st.caption(f"Muestra aleatoria de {len(muestra):,} pedidos del dataset.".replace(",", "."))

    factor = st.radio(
        "¿Qué factor quieres analizar?",
        ["Retraso en la entrega", "Número de productos", "Estado del cliente", "Categoría del producto"],
        horizontal=True,
    )

    orden = None
    if factor == "Retraso en la entrega":
        bins = [-np.inf, -10, -5, 0, 5, 10, np.inf]
        orden = ["10+ días antes", "5–9 antes", "0–4 antes", "1–5 tarde", "6–10 tarde", "10+ tarde"]
        grupo = pd.cut(muestra["dias_retraso"], bins=bins, labels=orden).astype(str)
    elif factor == "Número de productos":
        orden = ["1", "2", "3", "4+"]
        grupo = muestra["n_items"].clip(upper=4).astype(int).map({1: "1", 2: "2", 3: "3", 4: "4+"})
    elif factor == "Estado del cliente":
        grupo = muestra["customer_state"].astype(str)
    else:
        top = muestra["categoria"].value_counts().head(15).index
        grupo = muestra["categoria"].where(muestra["categoria"].isin(top))

    tabla = (
        pd.DataFrame({"grupo": grupo, "insatisfecho": muestra["insatisfecho"]})
        .dropna()
        .query("grupo != 'nan'")
        .groupby("grupo")["insatisfecho"]
        .agg(pct="mean", pedidos="count")
        .reset_index()
    )
    tabla["pct"] = tabla["pct"] * 100
    tabla = tabla[tabla["pedidos"] >= 30]  # grupos muy pequeños dan porcentajes poco confiables
    if orden is None:
        tabla = tabla.sort_values("pct", ascending=False)
        orden = tabla["grupo"].tolist()

    fig = px.bar(
        tabla, x="grupo", y="pct",
        text=tabla["pct"].round(0).astype(int).astype(str) + "%",
        hover_data={"pedidos": True, "pct": ":.1f"},
        category_orders={"grupo": orden},
        labels={"grupo": factor, "pct": "% de clientes insatisfechos", "pedidos": "Pedidos"},
        color_discrete_sequence=["#D1495B"],
    )
    fig.add_hline(y=PROMEDIO_MUESTRA, line_dash="dash", line_color="gray",
                  annotation_text=f"Promedio {PROMEDIO_MUESTRA:.1f}%")
    fig.update_layout(height=450, margin=dict(t=30))
    st.plotly_chart(fig)
    st.caption("Solo se muestran grupos con al menos 30 pedidos en la muestra.")

# ============================================================================
# 3. COMPARACIÓN DE MODELOS
# ============================================================================
with tab_comparacion:
    st.header("Comparación de los 3 modelos")
    st.markdown("Evaluación sobre el **conjunto de prueba** (19.165 pedidos que los modelos nunca vieron).")

    filas_base = [m for m in ["Línea base"] + NOMBRES_MODELOS if m in metricas.index]
    st.subheader("Métricas con umbral 0,5")
    st.dataframe(metricas.loc[filas_base].round(3))

    largo = (
        metricas.loc[[m for m in NOMBRES_MODELOS if m in metricas.index],
                     ["Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]]
        .reset_index(names="Modelo")
        .melt(id_vars="Modelo", var_name="Métrica", value_name="Valor")
    )
    fig = px.bar(largo, x="Métrica", y="Valor", color="Modelo", barmode="group",
                 text=largo["Valor"].round(2), color_discrete_map=COLORES)
    fig.update_layout(height=420, yaxis_range=[0, 1], margin=dict(t=30))
    st.plotly_chart(fig)

    st.subheader("Umbral óptimo según el costo para el negocio")
    ahorro_texto = f"{AHORRO_REALES:,}".replace(",", ".")
    st.markdown(
        "Supuesto ilustrativo: contactar a un cliente cuesta **R$ 10** y un cliente insatisfecho que no "
        "contactamos cuesta **R$ 50**. Con XGBoost y umbral "
        f"**{umbrales.get('XGBoost', 0.5):.2f}**, el costo baja un **{AHORRO_PCT}%** "
        f"(R$ {ahorro_texto}) frente a no hacer nada."
    )
    filas_umbral = [m for m in metricas.index if "umbral" in m]
    if filas_umbral:
        st.dataframe(metricas.loc[filas_umbral].round(3))

    col_a, col_b = st.columns(2)
    for col, archivo, titulo in [
        (col_a, "09_curvas_roc_pr.png", "Curvas ROC y Precision-Recall"),
        (col_b, "11_costo_umbral.png", "Costo total según el umbral"),
    ]:
        ruta = CARPETA_FIGURAS / archivo
        if ruta.exists():
            col.image(str(ruta), caption=titulo)

    st.success(
        "🏆 **Conclusión:** XGBoost es el mejor modelo (mayor ROC-AUC y PR-AUC, menos falsas alarmas). "
        "Los tres modelos tienen un desempeño similar porque el problema está dominado por una variable: "
        "si el pedido llegó tarde."
    )

# ============================================================================
# 4. SIMULADOR
# ============================================================================
with tab_simulador:
    st.header("Simulador de riesgo de insatisfacción")
    st.caption("Cambia los datos de un pedido entregado: las predicciones se actualizan en tiempo real.")

    categorias = sorted(muestra["categoria"].dropna().astype(str).unique())
    estados_cliente = sorted(muestra["customer_state"].dropna().astype(str).unique())
    estados_vendedor = sorted(muestra["seller_state"].dropna().astype(str).unique())
    medios_pago = sorted(muestra["tipo_pago"].dropna().astype(str).unique())
    categoria_comun = muestra["categoria"].mode().iat[0]

    def indice(opciones, valor):
        return opciones.index(valor) if valor in opciones else 0

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("#### 🚚 Entrega")
        dias_prometidos = st.slider("Días prometidos de entrega", 1, 60, int(round(medianas["dias_prometidos"])))
        dias_entrega_real = st.slider("Días que realmente tardó", 1, 90, int(round(medianas["dias_entrega_real"])))
        dias_a_transportadora = st.slider("Días hasta que el vendedor despachó", 0, 30,
                                          int(round(medianas["dias_a_transportadora"])))
        distancia_km = st.slider("Distancia vendedor–cliente (km)", 0, 4000,
                                 int(round(np.expm1(medianas["log_distancia_km"]), -1)), step=10)
    with col2:
        st.markdown("#### 🛒 Pedido")
        n_items = st.number_input("Número de productos", min_value=1, max_value=20, value=1)
        n_vendedores = st.number_input("Número de vendedores", min_value=1, max_value=5, value=1)
        precio_total = st.number_input("Precio total (R$)", min_value=1.0, max_value=10000.0, step=10.0,
                                       value=float(round(np.expm1(medianas["log_precio_total"]), 2)))
        flete_total = st.number_input("Valor del flete (R$)", min_value=0.0, max_value=1000.0, step=1.0,
                                      value=float(round(np.expm1(medianas["log_flete_total"]), 2)))
        categoria = st.selectbox("Categoría del producto", categorias, index=indice(categorias, categoria_comun))
    with col3:
        st.markdown("#### 👤 Cliente y pago")
        customer_state = st.selectbox("Estado del cliente", estados_cliente, index=indice(estados_cliente, "SP"))
        seller_state = st.selectbox("Estado del vendedor", estados_vendedor, index=indice(estados_vendedor, "SP"))
        tipo_pago = st.selectbox("Medio de pago", medios_pago, index=indice(medios_pago, "credit_card"))
        cuotas_max = st.slider("Número de cuotas", 1, 24, 1)

    with st.expander("⚙️ Más detalles del pedido (opcional)"):
        e1, e2, e3 = st.columns(3)
        peso_total_g = e1.number_input("Peso total (g)", min_value=0.0, max_value=50000.0, step=100.0,
                                       value=float(round(np.expm1(medianas["log_peso_total_g"]))))
        volumen_total_cm3 = e1.number_input("Volumen total (cm³)", min_value=0.0, max_value=500000.0, step=500.0,
                                            value=float(round(np.expm1(medianas["log_volumen_total_cm3"]))))
        n_fotos_prom = e2.number_input("Fotos del producto", min_value=0.0, max_value=20.0, step=1.0,
                                       value=float(round(medianas["n_fotos_prom"])))
        largo_desc_prom = e2.number_input("Largo de la descripción (caracteres)", min_value=0.0,
                                          max_value=5000.0, step=50.0,
                                          value=float(round(medianas["largo_desc_prom"])))
        horas_aprobacion = e3.number_input("Horas hasta aprobar el pago", min_value=0.0, max_value=200.0,
                                           step=1.0, value=float(round(medianas["horas_aprobacion"], 1)))
        n_pagos = e3.number_input("Número de pagos", min_value=1, max_value=10, value=1)
        mes_nombre = e1.selectbox("Mes de la compra", MESES, index=int(medianas["mes_compra"]) - 1)
        dia_nombre = e2.selectbox("Día de la compra", DIAS_SEMANA, index=0)

    # ---------- Construimos la fila con las 25 variables, igual que en el notebook ----------
    dias_retraso = dias_entrega_real - dias_prometidos
    fila = pd.DataFrame([{
        "dias_entrega_real": float(dias_entrega_real),
        "dias_prometidos": float(dias_prometidos),
        "dias_retraso": float(dias_retraso),
        "horas_aprobacion": float(horas_aprobacion),
        "dias_a_transportadora": float(dias_a_transportadora),
        "log_precio_total": float(np.log1p(precio_total)),
        "log_flete_total": float(np.log1p(flete_total)),
        "ratio_flete": float(flete_total / precio_total),
        "log_peso_total_g": float(np.log1p(peso_total_g)),
        "log_volumen_total_cm3": float(np.log1p(volumen_total_cm3)),
        "log_distancia_km": float(np.log1p(distancia_km)),
        "n_items": float(n_items),
        "n_vendedores": float(n_vendedores),
        "n_fotos_prom": float(n_fotos_prom),
        "largo_desc_prom": float(largo_desc_prom),
        "cuotas_max": float(cuotas_max),
        "n_pagos": float(n_pagos),
        "mes_compra": float(MESES.index(mes_nombre) + 1),
        "dia_semana_compra": float(DIAS_SEMANA.index(dia_nombre)),
        "entregado_tarde": int(dias_retraso > 0),
        "mismo_estado": int(customer_state == seller_state),
        "categoria": categoria,
        "customer_state": customer_state,
        "seller_state": seller_state,
        "tipo_pago": tipo_pago,
    }])
    fila = fila[variables["VARS_NUM"] + variables["VARS_BIN"] + variables["VARS_CAT"]]

    modelos = cargar_modelos()
    probabilidades = predecir(modelos, fila)

    st.divider()
    if dias_retraso > 0:
        st.warning(f"🚚 El pedido llegó **{dias_retraso} día(s) tarde** respecto a la fecha prometida.")
    elif dias_retraso < 0:
        st.info(f"🚚 El pedido llegó **{-dias_retraso} día(s) antes** de la fecha prometida.")
    else:
        st.info("🚚 El pedido llegó justo el día prometido.")

    st.subheader("Probabilidad de insatisfacción según cada modelo")
    columnas = st.columns(3)
    for col, nombre in zip(columnas, NOMBRES_MODELOS):
        prob = probabilidades[nombre]
        umbral = float(umbrales.get(nombre, 0.5))
        with col:
            st.metric(nombre, f"{prob:.0%}")
            st.progress(min(max(prob, 0.0), 1.0))
            decision = "🔴 Contactar" if prob >= umbral else "🟢 No contactar"
            st.caption(f"Umbral óptimo {umbral:.2f} → {decision}")

    prob_xgb = probabilidades["XGBoost"]
    umbral_xgb = float(umbrales.get("XGBoost", 0.5))
    if prob_xgb >= umbral_xgb:
        st.error(
            f"### 🔴 Riesgo ALTO de reseña negativa\n"
            f"Según XGBoost (el mejor modelo), la probabilidad es **{prob_xgb:.0%}**, por encima del umbral "
            f"óptimo de {umbral_xgb:.2f}.  \n**Recomendación:** contactar al cliente antes de que publique su "
            f"reseña (llamada, disculpa o cupón de descuento)."
        )
    else:
        st.success(
            f"### 🟢 Riesgo bajo de reseña negativa\n"
            f"Según XGBoost (el mejor modelo), la probabilidad es **{prob_xgb:.0%}**, por debajo del umbral "
            f"óptimo de {umbral_xgb:.2f}.  \n**Recomendación:** no es necesario contactar al cliente."
        )

    st.caption(
        "ℹ️ Los modelos se entrenaron dando más peso a los clientes insatisfechos (balanceo de clases), "
        "por eso sus probabilidades tienden a ser altas. La decisión se toma comparando contra el umbral "
        "óptimo de cada modelo, no contra 50%."
    )
