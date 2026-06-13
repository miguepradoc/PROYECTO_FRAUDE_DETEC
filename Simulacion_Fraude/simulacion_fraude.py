import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# =====================================================================
# CONFIGURACIÓN ESTÉTICA PARA LA TERMINAL
# =====================================================================
ENCABEZADO = "═" * 65
LINEA_SIMPLE = "─" * 65


def mostrar_titulo(titulo):
    print(f"\n{ENCABEZADO}")
    print(f" 🛡️  {titulo.upper()} ")
    print(f"{ENCABEZADO}")


# =====================================================================
# 1. MÓDULO DE SIMULACIÓN Y GENERACIÓN DE DATOS
# =====================================================================
def generar_datos_bancarios(total_registros=2000, semilla=42):
    """Simula transacciones bancarias ficticias y les inyecta reglas de fraude."""
    np.random.seed(semilla)

    # Generación aleatoria de variables transacionales
    montos = np.random.uniform(5, 5000, total_registros)
    horas = np.random.randint(0, 24, total_registros)
    indice_rareza = np.random.randint(1, 11, total_registros)

    # Construcción del DataFrame base (0 = Transacción Legítima)
    dataset = pd.DataFrame(
        {
            "Monto_USD": montos,
            "Hora_Operacion": horas,
            "Indice_Inusual": indice_rareza,
            "Es_Fraude": 0,
        }
    )

    # INYECCIÓN DE REGLAS LÓGICAS (Simulación del comportamiento delictivo)
    # Condición A: Montos muy altos operados durante la madrugada.
    # Condición B: Comercios con un índice de rareza extremo (puntuación > 8).
    patron_fraude = (
        (dataset["Monto_USD"] > 3500) & (dataset["Hora_Operacion"] < 5)
    ) | (dataset["Indice_Inusual"] > 8)

    dataset.loc[patron_fraude, "Es_Fraude"] = 1

    return dataset


# =====================================================================
# 2. MÓDULO DE ENTRENAMIENTO DEL MODELO (PIPELINE DE ML)
# =====================================================================
def entrenar_sistema_seguridad(dataset):
    """Prepara los datos y entrena el algoritmo Random Forest."""
    # Separación de características (X) y etiquetas (y)
    X = dataset[["Monto_USD", "Hora_Operacion", "Indice_Inusual"]]
    y = dataset["Es_Fraude"]

    # División clásica: 80% Entrenamiento y 20% Prueba
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    # Instanciación y entrenamiento del modelo
    clasificador = RandomForestClassifier(n_estimators=100, random_state=42)
    clasificador.fit(X_train, y_train)

    return clasificador, X_test, y_test


# =====================================================================
# 3. MÓDULO DE MONITOREO EN VIVO (SIMULACIÓN DE PASARELA)
# =====================================================================
def evaluar_nueva_transaccion(modelo, monto, hora, rareza):
    """Simula la evaluación en tiempo real de una compra entrante en el banco."""
    transaccion = pd.DataFrame(
        {
            "Monto_USD": [monto],
            "Hora_Operacion": [hora],
            "Indice_Inusual": [rareza],
        }
    )

    prediccion = modelo.predict(transaccion)

    print(f"\n💸 Evaluando transacción: ${monto} | Hora: {hora}:00 | Riesgo: {rareza}/10")
    print(LINEA_SIMPLE)

    if prediccion[0] == 1:
        print(" 🚨 ALERTA DE SEGURIDAD: ¡Transacción Bloqueada Automáticamente!")
        print("    [Motivo: Patrón de comportamiento altamente anómalo detectado]")
    else:
        print(" ✅ TRANSACCIÓN APROBADA: Procesada con éxito de forma segura.")
    print(LINEA_SIMPLE)


# =====================================================================
# EJECUCIÓN PRINCIPAL DEL SISTEMA (MAIN)
# =====================================================================
if __name__ == "__main__":

    # --- Fase 1: Simulación de Entorno ---
    mostrar_titulo("Fase 1: Motor de Simulación de Datos Bancarios")
    datos_banco = generar_datos_bancarios()

    resumen_clases = datos_banco["Es_Fraude"].value_counts()
    print(f" 🟢 Transacciones Legítimas Simuladas: {resumen_clases[0]}")
    print(f" 🔴 Transacciones Fraudulentas Simuladas: {resumen_clases[1]}")
    print(f" 📊 Distribución total en memoria: {len(datos_banco)} registros.")

    # --- Fase 2: Inteligencia Artificial ---
    mostrar_titulo("Fase 2: Entrenamiento del Pipeline de Machine Learning")
    print(" ⚙️  Procesando datos con Random Forest Classifier...")
    modelo_entrenado, X_prueba, y_prueba = entrenar_sistema_seguridad(
        datos_banco
    )
    print(" 🔥 ¡Modelo entrenado con éxito en Visual Studio Code!")

    # --- Fase 3: Evaluación de Métricas ---
    mostrar_titulo("Fase 3: Reporte de Rendimiento del Sistema Predictivo")
    predicciones = modelo_entrenado.predict(X_prueba)

    print("\n[MÉTRICAS DE CLASIFICACIÓN]")
    print(classification_report(y_prueba, predicciones))

    print("[MATRIZ DE CONFUSIÓN]")
    matriz = confusion_matrix(y_prueba, predicciones)
    print(f"  [{matriz[0][0]} Legítimas detectadas correctamente]")
    print(f"  [{matriz[1][1]} Fraudes detectados correctamente]")

    # --- Fase 4: Pruebas del Core en Tiempo Real ---
    mostrar_titulo("Fase 4: Pasarela de Pagos del Banco en Tiempo Real")

    # Prueba 1: Un escenario fraudulento inyectado
    evaluar_nueva_transaccion(
        modelo=modelo_entrenado, monto=4150.0, hora=2, rareza=9
    )

    # Prueba 2: Un escenario de un usuario normal comprando de día
    evaluar_nueva_transaccion(
        modelo=modelo_entrenado, monto=45.50, hora=14, rareza=2
    )