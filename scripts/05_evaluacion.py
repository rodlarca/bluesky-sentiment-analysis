import json
import re
import unicodedata

import pandas as pd
import torch

from pathlib import Path
from transformers import pipeline

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)


# =====================================================
# CONFIGURACIÓN
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "datos"
RESULTS_DIR = BASE_DIR / "resultados"

INPUT_FILE = DATA_DIR / "ia_tweets.csv"

OUTPUT_CSV = RESULTS_DIR / "evaluacion_predicciones.csv"
OUTPUT_JSON = RESULTS_DIR / "evaluacion_metricas.json"
OUTPUT_MATRIX = RESULTS_DIR / "matriz_confusion.csv"

MODEL_NAME = "pysentimiento/robertuito-sentiment-analysis"

SAMPLE_SIZE = 500
RANDOM_STATE = 42
BATCH_SIZE = 16

LABELS = ["POS", "NEG", "NEU"]

LABEL_MAP = {
    "P": "POS",
    "N": "NEG",
    "NEU": "NEU"
}


# =====================================================
# LIMPIEZA DE TEXTO
# =====================================================

def limpiar_texto(texto):

    texto = unicodedata.normalize("NFC", texto)

    texto = re.sub(
        r"https?://\S+|www\.\S+",
        "",
        texto
    )

    texto = re.sub(
        r"(?<!\w)@[\w.-]+",
        "",
        texto
    )

    texto = re.sub(
        r"(?<!\w)#(\w+)",
        r"\1",
        texto
    )

    texto = re.sub(r"\s+", " ", texto)

    return texto.strip()


# =====================================================
# PROGRAMA PRINCIPAL
# =====================================================

def main():

    print("=" * 70)
    print("EVALUACIÓN DEL ANALIZADOR DE SENTIMIENTOS")
    print("=" * 70)

    # Cargar dataset externo
    df = pd.read_csv(INPUT_FILE)

    print(f"Registros originales: {len(df)}")

    df = df[["ID", "text", "polarity"]].copy()

    df = df.dropna(subset=["text", "polarity"])

    # Homologar etiquetas
    df["sentimiento_real"] = df["polarity"].map(
        LABEL_MAP
    )

    df = df.dropna(subset=["sentimiento_real"])

    # Limpiar textos
    df["texto_limpio"] = df["text"].apply(
        limpiar_texto
    )

    df = df[df["texto_limpio"].ne("")].copy()

    # Excluir textos con etiquetas contradictorias
    cantidad_etiquetas = (
        df.groupby("texto_limpio")["sentimiento_real"]
        .transform("nunique")
    )

    df = df[cantidad_etiquetas == 1].copy()

    # Eliminar duplicados
    df = df.drop_duplicates(
        subset=["texto_limpio"]
    ).copy()

    print(f"Registros disponibles: {len(df)}")

    # Seleccionar muestra estratificada
    if len(df) > SAMPLE_SIZE:

        _, muestra = train_test_split(
            df,
            test_size=SAMPLE_SIZE,
            random_state=RANDOM_STATE,
            stratify=df["sentimiento_real"]
        )

    else:

        muestra = df.copy()

    muestra = muestra.reset_index(drop=True)

    print(f"Comentarios para evaluación: {len(muestra)}")

    print("\nDISTRIBUCIÓN REAL")
    print(muestra["sentimiento_real"].value_counts())

    # Cargar el modelo preentrenado
    device = 0 if torch.cuda.is_available() else -1

    print("\nCargando modelo RoBERTuito...")

    clasificador = pipeline(
        "sentiment-analysis",
        model=MODEL_NAME,
        tokenizer=MODEL_NAME,
        device=device
    )

    textos = muestra["texto_limpio"].tolist()

    predicciones = []

    print("\nGenerando predicciones...")

    for inicio in range(0, len(textos), BATCH_SIZE):

        lote = textos[inicio:inicio + BATCH_SIZE]

        resultados = clasificador(
            lote,
            batch_size=BATCH_SIZE,
            truncation=True
        )

        predicciones.extend(resultados)

        print(
            f"Evaluados: "
            f"{len(predicciones)}/{len(textos)}"
        )

    muestra["sentimiento_predicho"] = [
        resultado["label"]
        for resultado in predicciones
    ]

    muestra["confianza"] = [
        resultado["score"]
        for resultado in predicciones
    ]

    muestra["acierto"] = (
        muestra["sentimiento_real"]
        == muestra["sentimiento_predicho"]
    )

    # =================================================
    # MÉTRICAS DE EVALUACIÓN
    # =================================================

    y_real = muestra["sentimiento_real"]
    y_pred = muestra["sentimiento_predicho"]

    reporte = classification_report(
        y_real,
        y_pred,
        labels=LABELS,
        digits=4,
        zero_division=0
    )

    metricas = classification_report(
        y_real,
        y_pred,
        labels=LABELS,
        output_dict=True,
        zero_division=0
    )

    accuracy = accuracy_score(
        y_real,
        y_pred
    )

    matriz = confusion_matrix(
        y_real,
        y_pred,
        labels=LABELS
    )

    df_matriz = pd.DataFrame(
        matriz,
        index=[f"Real_{label}" for label in LABELS],
        columns=[f"Pred_{label}" for label in LABELS]
    )

    print("\n" + "=" * 70)
    print("RESULTADOS DE LA EVALUACIÓN")
    print("=" * 70)

    print(f"Accuracy: {accuracy:.4f}")

    print("\nREPORTE DE CLASIFICACIÓN")
    print(reporte)

    print("\nMATRIZ DE CONFUSIÓN")
    print(df_matriz)

    # =================================================
    # GUARDAR RESULTADOS
    # =================================================

    muestra.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    df_matriz.to_csv(
        OUTPUT_MATRIX,
        encoding="utf-8-sig"
    )

    resultados_finales = {
        "modelo": MODEL_NAME,
        "dataset": INPUT_FILE.name,
        "registros_evaluados": len(muestra),
        "random_state": RANDOM_STATE,
        "accuracy": float(accuracy),
        "metricas": metricas,
        "matriz_confusion": matriz.tolist(),
        "orden_etiquetas": LABELS
    }

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as archivo:

        json.dump(
            resultados_finales,
            archivo,
            ensure_ascii=False,
            indent=4
        )

    print("\nARCHIVOS GENERADOS")

    print(f"Predicciones: {OUTPUT_CSV}")
    print(f"Métricas: {OUTPUT_JSON}")
    print(f"Matriz de confusión: {OUTPUT_MATRIX}")


if __name__ == "__main__":
    main()