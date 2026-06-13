import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

# Configuración de la página web
st.set_page_config(page_title="Core Bancario - Prevención de Fraude", page_icon="🛡️")

# ==========================================
# ENTRENAMIENTO PREVIO DEL MODELO (BACKEND)
# ==========================================


@st.cache_resource  # Mantiene el modelo en memoria para que no se reentrene a cada rato
def inicializar_sistema():
    np.random.seed(42)
    # Generamos los 2000 datos simulados
    montos = np.random.uniform(5, 5000, 2000)
    horas = np.random.randint(0, 24, 2000)
    rareza = np.random.randint(1, 11, 2000)

    df = pd.DataFrame(
        {
            "Monto_USD": montos,
            "Hora_Operacion": horas,
            "Indice_Inusual": rareza,
            "Es_Fraude": 0,
        }
    )
    # Regla oculta
    df.loc[
        (df["Monto_USD"] > 3500) & (df["Hora_Operacion"] < 5)
        | (df["Indice_Inusual"] > 8),
        "Es_Fraude",
    ] = 1

    X = df[["Monto_USD", "Hora_Operacion", "Indice_Inusual"]]
    y = df["Es_Fraude"]

    modelo = RandomForestClassifier(n_estimators=100, random_state=42)
    modelo.fit(X, y)
    return modelo


# Cargar el cerebro de la IA
modelo_banco = inicializar_sistema()

# ==========================================
# DISEÑO DE LA INTERFAZ DE USUARIO (FRONTEND)
# ==========================================
st.title("🛡️ Sistema de Monitoreo Antifraude en Tiempo Real")
st.write(
    "Esta interfaz simula la pasarela de pagos de un banco utilizando el algoritmo **Random Forest** corriendo en segundo plano."
)

st.markdown("---")

# Estructurar la página en dos columnas para el formulario
col1, col2 = st.columns(2)

with col1:
    st.subheader("📝 Datos de la Transacción Entrante")
    monto_input = st.number_input(
        "Monto de la Operación ($):", min_value=1.0, max_value=10000.0, value=150.0
    )
    hora_input = st.slider(
        "Hora del día (Formato 24h):", min_value=0, max_value=23, value=12
    )
    rareza_input = st.slider(
        "Índice de Rareza del Comercio (1 al 10):", min_value=1, max_value=10, value=2
    )

with col2:
    st.subheader("🔍 Estado de Evaluación")
    st.write("Configura los parámetros a la izquierda y presiona el botón.")

    # 🔳 EL BOTÓN INTERACTIVO HTML
    if st.button("Evaluar Transacción"):
        # Crear el dataframe con la nueva entrada del usuario
        nueva_transaccion = pd.DataFrame(
            {
                "Monto_USD": [monto_input],
                "Hora_Operacion": [hora_input],
                "Indice_Inusual": [rareza_input],
            }
        )

        # Realizar la predicción en vivo
        prediccion = modelo_banco.predict(nueva_transaccion)

        # Mostrar alertas visuales dinámicas de HTML
        if prediccion[0] == 1:
            st.error("🚨 TRANSACCIÓN BLOQUEADA")
            st.warning(
                "**Motivo:** El modelo detectó un patrón de comportamiento de alto riesgo financiero."
            )
        else:
            st.success("✅ TRANSACCIÓN APROBADA")
            st.info(
                "La operación cumple con los parámetros seguros del tarjetahabiente."
            )