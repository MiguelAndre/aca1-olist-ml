# 📦 ¿Quedará insatisfecho el cliente? Predicción de reseñas negativas en Olist

**Proyecto integrador ACA 1: Aprendizaje Automático y Redes Neuronales**
Corporación Unificada Nacional de Educación Superior (CUN) · Especialización en Inteligencia Artificial
Docente: **Hamilton Rivera Flor**

| 🔗 Enlace | |
|---|---|
| 🚀 **App en Streamlit** | https://aca1-olist-ml-jo5apr64lqmwj23uaafpgh.streamlit.app |
| 🎥 **Video de sustentación** | https://youtu.be/wPLlDK0mL1I |
| 📓 **Notebook** | [`notebook/ACA1_Olist_ML.ipynb`](notebook/ACA1_Olist_ML.ipynb) |

## 👥 Integrantes
- Adriana Marcela Guaman Rincon
- Miguel Andrés Hernández Lizarazo
- Alejandro Hurtado Benavides
- Diego Alejandro Morales Campos
- Ivan Felipe Ruiz Davila

---

## 🎯 Problema de negocio
Olist es un marketplace brasileño. Cuando un cliente queda insatisfecho deja una reseña negativa, y eso afecta la reputación de los vendedores y la recompra.

> **Pregunta:** ¿podemos predecir, en el momento en que se entrega un pedido, si el cliente dejará una reseña negativa (1–2 estrellas), para que el equipo de servicio al cliente actúe antes?

- **Variable objetivo:** `insatisfecho` = 1 si la reseña es de 1 o 2 estrellas.
- **Tipo de problema:** clasificación binaria con clases desbalanceadas (12,8% de positivos).
- **Regla contra la fuga de datos:** solo se usa información disponible al momento de la entrega. No se usan el texto ni las fechas de la reseña.

## 🗂️ Datos
[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (Kaggle): **9 tablas relacionadas**, unos 100.000 pedidos entre 2016 y 2018.

```
customers ──(zip)── geolocation ──(zip)── sellers
    │                                        │
 ORDERS ──┬── order_items ── products ── category_translation
          ├── order_payments
          └── order_reviews  (→ variable objetivo)
```

Las tablas se integraron en **una tabla maestra de 95.822 pedidos entregados**, con un pedido por fila. Las relaciones 1:N se resumieron con `groupby` y se verificó que `order_id` siguiera siendo único.

## 🛠️ Metodología
1. **EDA:** balance de clases, nulos y relación de la insatisfacción con el retraso, la región, la categoría y el número de productos.
2. **Ingeniería de variables (25):** días de entrega real y prometidos, días de retraso, distancia vendedor–cliente (fórmula de Haversine), flete/precio, número de productos y vendedores, cuotas, etc. Además, transformación logarítmica de las variables sesgadas.
3. **Preprocesamiento:** `Pipeline` + `ColumnTransformer` con imputación por mediana, `StandardScaler` y `OneHotEncoder`. Se ajusta **solo con los datos de entrenamiento**. División estratificada 80/20.
4. **Modelado:** línea base, **Regresión Logística**, **XGBoost** y **Red Neuronal MLP** (Keras). Hiperparámetros ajustados con validación cruzada estratificada y manejo del desbalance (`class_weight` / `scale_pos_weight`).
5. **Evaluación:** Precision, Recall, F1, ROC-AUC y PR-AUC, curvas ROC/PR, matrices de confusión y **umbral óptimo según el costo para el negocio**.
6. **Despliegue:** app interactiva en Streamlit Community Cloud.

## 📊 Resultados (conjunto de prueba: 19.165 pedidos)

| Modelo | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Línea base (siempre "satisfecho") | 0,000 | 0,000 | 0,000 | 0,500 | 0,128 |
| Regresión Logística | 0,345 | 0,544 | 0,422 | 0,756 | 0,427 |
| **XGBoost** 🏆 | **0,366** | 0,555 | **0,441** | **0,767** | **0,485** |
| Red Neuronal MLP | 0,327 | **0,577** | 0,417 | 0,759 | 0,451 |

*Métricas con umbral 0,5. ROC-AUC y PR-AUC no dependen del umbral.*

**Umbral óptimo por costo** (supuesto ilustrativo: R$ 10 por contacto y R$ 50 por insatisfecho no contactado): con **XGBoost y umbral 0,63**, el costo total baja de R$ 122.700 a R$ 88.910, un **ahorro del 28%** frente a no hacer nada.

### Conclusiones
- **El retraso en la entrega es el factor dominante:** con más de 5 días de retraso, la insatisfacción llega al 77–79%, frente a 9–11% cuando el pedido llega a tiempo.
- Los pedidos con **varios productos o vendedores** tienen hasta 3 veces más insatisfacción.
- **XGBoost es el mejor modelo**, aunque los tres rinden parecido: el problema está dominado por una sola variable y ganaron las configuraciones simples.
- Hay causas de insatisfacción que **no están en los datos**, como la calidad del producto o si llegó dañado. Eso limita el desempeño de cualquier modelo.

## 📁 Estructura del repositorio
```
├── app.py                  # App de Streamlit (4 pestañas)
├── requirements.txt        # Librerías con las mismas versiones de Google Colab
├── notebook/
│   └── ACA1_Olist_ML.ipynb # Integración, EDA, preprocesamiento, modelado y evaluación
├── modelos/
│   ├── modelo_lr.joblib          # Pipeline: preprocesamiento + Regresión Logística
│   ├── modelo_xgb.joblib         # Pipeline: preprocesamiento + XGBoost
│   ├── modelo_mlp.keras          # Red neuronal MLP
│   ├── preprocesador_mlp.joblib  # Preprocesamiento de la red neuronal
│   ├── variables.json            # Lista de las 25 variables
│   ├── umbrales.json             # Umbral óptimo de cada modelo
│   ├── metricas.csv              # Métricas en el conjunto de prueba
│   └── muestra_app.csv           # Muestra de 5.000 pedidos para la app
└── figuras/                # Gráficas del EDA y la evaluación
```

## ▶️ Cómo reproducirlo
1. Abre el notebook en **Google Colab**. El dataset se descarga automáticamente con `kagglehub`.
2. Ejecuta todas las celdas: *Entorno de ejecución → Ejecutar todas*.
3. La app se publica desde este repositorio en [Streamlit Community Cloud](https://share.streamlit.io) con **Python 3.13**.

**Tecnologías:** Python · pandas · scikit-learn · XGBoost · TensorFlow/Keras · Streamlit · Plotly
