import re
import json
import unicodedata

import pandas as pd
import spacy

from pathlib import Path


# =====================================================
# CONFIGURACIÓN
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "datos"
RESULTS_DIR = BASE_DIR / "resultados"

INPUT_FILE = DATA_DIR / "comentarios_raw_20261201_192637.jsonl"

OUTPUT_JSONL = DATA_DIR / "comentarios_procesados.jsonl"
OUTPUT_CSV = DATA_DIR / "comentarios_procesados.csv"

STATS_FILE = RESULTS_DIR / "preprocesamiento_stats.json"


# =====================================================
# LIMPIEZA DE TEXTO
# =====================================================

def limpiar_texto(texto):

    texto = unicodedata.normalize("NFC", texto)

    # Eliminar enlaces web
    texto = re.sub(
        r"https?://\S+|www\.\S+",
        "",
        texto
    )

    # Eliminar menciones
    texto = re.sub(
        r"(?<!\w)@[\w.-]+",
        "",
        texto
    )

    # Conservar contenido de hashtags
    texto = re.sub(
        r"(?<!\w)#(\w+)",
        r"\1",
        texto
    )

    # Normalizar espacios y saltos de línea
    texto = re.sub(r"\s+", " ", texto)

    return texto.strip()


# =====================================================
# IDENTIFICACIÓN DEL IDIOMA DECLARADO
# =====================================================

def es_espanol(idiomas):

    return (
        isinstance(idiomas, list)
        and "es" in idiomas
    )


# =====================================================
# TOKENIZACIÓN Y LEMATIZACIÓN
# =====================================================

def procesar_nlp(doc):

    tokens = []
    lemas = []

    for token in doc:

        if token.is_space:
            continue

        tokens.append(token.text)

        # Omitir puntuación, pero no emojis
        if token.is_punct:
            continue

        lema = token.lemma_ or token.text

        lemas.append(lema.lower())

    return {
        "tokens": tokens,
        "lemas": lemas,
        "texto_lematizado": " ".join(lemas)
    }


# =====================================================
# PROGRAMA PRINCIPAL
# =====================================================

def main():

    print("=" * 70)
    print("PREPROCESAMIENTO DE COMENTARIOS")
    print("=" * 70)

    df = pd.read_json(INPUT_FILE, lines=True)

    stats = {
        "registros_originales": len(df)
    }

    # -------------------------------------------------
    # Eliminar URI duplicadas
    # -------------------------------------------------

    antes = len(df)

    df = df.drop_duplicates(subset=["uri"]).copy()

    stats["uris_duplicadas_eliminadas"] = antes - len(df)

    # -------------------------------------------------
    # Eliminar textos originales vacíos
    # -------------------------------------------------

    antes = len(df)

    df = df[df["texto"].str.strip().ne("")].copy()

    stats["textos_vacios_eliminados"] = antes - len(df)

    # -------------------------------------------------
    # Filtrar comentarios declarados en español
    # -------------------------------------------------

    antes = len(df)

    df = df[df["idiomas"].apply(es_espanol)].copy()

    stats["otros_idiomas_eliminados"] = antes - len(df)

    # -------------------------------------------------
    # Limpieza de texto
    # -------------------------------------------------

    df["texto_limpio"] = df["texto"].apply(limpiar_texto)

    antes = len(df)

    df = df[df["texto_limpio"].ne("")].copy()

    stats["vacios_despues_limpieza"] = antes - len(df)

    # -------------------------------------------------
    # Eliminar textos duplicados normalizados
    # -------------------------------------------------

    antes = len(df)

    df["clave_texto"] = (
        df["texto_limpio"]
        .str.casefold()
    )

    df = df.drop_duplicates(
        subset=["clave_texto"]
    ).copy()

    df = df.drop(columns=["clave_texto"])

    stats["textos_duplicados_eliminados"] = antes - len(df)

    # -------------------------------------------------
    # Cargar modelo spaCy
    # -------------------------------------------------

    print("\nCargando modelo NLP en español...")

    nlp = spacy.load("es_core_news_sm")

    stats["version_spacy"] = spacy.__version__
    stats["version_modelo_spacy"] = nlp.meta["version"]

    # -------------------------------------------------
    # Procesamiento NLP por lotes
    # -------------------------------------------------

    print("Tokenizando y lematizando comentarios...")

    resultados = []

    for doc in nlp.pipe(
        df["texto_limpio"].tolist(),
        batch_size=64
    ):

        resultados.append(procesar_nlp(doc))

    df["tokens"] = [
        r["tokens"] for r in resultados
    ]

    df["lemas"] = [
        r["lemas"] for r in resultados
    ]

    df["texto_lematizado"] = [
        r["texto_lematizado"] for r in resultados
    ]

    df["cantidad_tokens"] = df["tokens"].apply(len)

    # Identificador interno para el etiquetado
    df = df.reset_index(drop=True)

    df.insert(
        0,
        "id_comentario",
        range(1, len(df) + 1)
    )

    # -------------------------------------------------
    # Estadísticas finales
    # -------------------------------------------------

    stats["registros_finales"] = len(df)

    stats["registros_eliminados"] = (
        stats["registros_originales"] - len(df)
    )

    stats["porcentaje_conservado"] = round(
        len(df) / stats["registros_originales"] * 100,
        2
    )

    stats["promedio_tokens"] = float(
        df["cantidad_tokens"].mean()
    )

    stats["textos_lematizados_vacios"] = int(
        df["texto_lematizado"].eq("").sum()
    )

    # -------------------------------------------------
    # Almacenamiento
    # -------------------------------------------------

    df.to_json(
        OUTPUT_JSONL,
        orient="records",
        lines=True,
        force_ascii=False
    )

    df.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    with open(STATS_FILE, "w", encoding="utf-8") as f:

        json.dump(
            stats,
            f,
            ensure_ascii=False,
            indent=4
        )

    # -------------------------------------------------
    # Ejemplos de procesamiento
    # -------------------------------------------------

    print("\nEJEMPLOS DE PREPROCESAMIENTO")

    muestra = df.sample(
        n=min(5, len(df)),
        random_state=42
    )

    for _, row in muestra.iterrows():

        print("\n" + "-" * 70)

        print(f"Original: {row['texto']}")
        print(f"Limpio: {row['texto_limpio']}")
        print(f"Tokens: {row['tokens']}")
        print(f"Lematizado: {row['texto_lematizado']}")

    # -------------------------------------------------
    # Resumen
    # -------------------------------------------------

    print("\n" + "=" * 70)
    print("RESUMEN DE PREPROCESAMIENTO")
    print("=" * 70)

    for clave, valor in stats.items():

        print(f"{clave}: {valor}")

    print(f"\nJSONL: {OUTPUT_JSONL}")
    print(f"CSV: {OUTPUT_CSV}")
    print(f"Estadísticas: {STATS_FILE}")


if __name__ == "__main__":

    main()