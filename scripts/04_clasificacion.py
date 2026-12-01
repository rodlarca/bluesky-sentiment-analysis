import json
import pandas as pd
import torch

from pathlib import Path
from transformers import pipeline


# =====================================================
# CONFIGURACIÓN
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "datos"
RESULTS_DIR = BASE_DIR / "resultados"

INPUT_FILE = DATA_DIR / "comentarios_procesados.jsonl"

OUTPUT_CSV = DATA_DIR / "comentarios_clasificados.csv"

STATS_FILE = RESULTS_DIR / "clasificacion_stats.json"

MODEL_NAME = "pysentimiento/robertuito-sentiment-analysis"

BATCH_SIZE = 16

ETIQUETAS = {
    "POS": "Positivo",
    "NEG": "Negativo",
    "NEU": "Neutro"
}


# =====================================================
# PROGRAMA PRINCIPAL
# =====================================================

def main():

    print("=" * 70)
    print("ANÁLISIS DE SENTIMIENTOS")
    print("=" * 70)

    # Cargar comentarios procesados
    df = pd.read_json(INPUT_FILE, lines=True)

    print(f"Comentarios disponibles: {len(df)}")

    # Seleccionar dispositivo
    device = 0 if torch.cuda.is_available() else -1

    print(f"Dispositivo: {'GPU' if device == 0 else 'CPU'}")

    # Cargar modelo preentrenado
    print("\nCargando modelo RoBERTuito...")

    clasificador = pipeline(
        "sentiment-analysis",
        model=MODEL_NAME,
        tokenizer=MODEL_NAME,
        device=device
    )

    # Utilizar texto limpio para conservar el contexto
    textos = df["texto_limpio"].tolist()

    predicciones = []

    # Clasificación por lotes
    print("\nClasificando comentarios...")

    for inicio in range(0, len(textos), BATCH_SIZE):

        lote = textos[inicio:inicio + BATCH_SIZE]

        resultados = clasificador(
            lote,
            batch_size=BATCH_SIZE,
            truncation=True
        )

        predicciones.extend(resultados)

        print(
            f"Procesados: "
            f"{len(predicciones)}/{len(textos)}"
        )

    # Incorporar resultados al dataset
    df["etiqueta"] = [
        resultado["label"]
        for resultado in predicciones
    ]

    df["sentimiento"] = df["etiqueta"].map(ETIQUETAS)

    df["confianza"] = [
        resultado["score"]
        for resultado in predicciones
    ]

    # Distribución de sentimientos
    distribucion = (
        df["sentimiento"]
        .value_counts()
        .reindex(ETIQUETAS.values(), fill_value=0)
    )

    porcentajes = (
        distribucion / len(df) * 100
    ).round(2)

    # Guardar comentarios clasificados
    df.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    # Generar estadísticas
    estadisticas = {
        "modelo": MODEL_NAME,
        "total_comentarios": len(df),
        "distribucion_sentimientos": {
            clave: int(valor)
            for clave, valor in distribucion.items()
        },
        "porcentajes_sentimientos": {
            clave: float(valor)
            for clave, valor in porcentajes.items()
        },
        "confianza_promedio": float(
            df["confianza"].mean()
        )
    }

    with open(STATS_FILE, "w", encoding="utf-8") as archivo:

        json.dump(
            estadisticas,
            archivo,
            ensure_ascii=False,
            indent=4
        )

    # Mostrar resultados
    print("\n" + "=" * 70)
    print("RESULTADOS DEL ANÁLISIS DE SENTIMIENTOS")
    print("=" * 70)

    print(f"Total de comentarios: {len(df)}")

    for sentimiento, cantidad in distribucion.items():

        porcentaje = porcentajes[sentimiento]

        print(
            f"{sentimiento}: "
            f"{cantidad} ({porcentaje:.2f}%)"
        )

    print(
        f"Confianza promedio: "
        f"{df['confianza'].mean():.4f}"
    )

    # Mostrar ejemplos de cada sentimiento
    for sentimiento in ETIQUETAS.values():

        print("\n" + "-" * 70)
        print(f"EJEMPLOS: {sentimiento.upper()}")
        print("-" * 70)

        ejemplos = df[
            df["sentimiento"] == sentimiento
        ].head(3)

        for _, fila in ejemplos.iterrows():

            print(f"Comentario: {fila['texto']}")
            print(f"Confianza: {fila['confianza']:.4f}")
            print()

    print(f"\nDataset: {OUTPUT_CSV}")
    print(f"Estadísticas: {STATS_FILE}")


if __name__ == "__main__":
    main()