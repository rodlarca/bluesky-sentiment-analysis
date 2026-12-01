import pandas as pd
from pathlib import Path

# =====================================================
# CONFIGURACIÓN
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "datos"
RESULTS_DIR = BASE_DIR / "resultados"

INPUT_FILE = DATA_DIR / "comentarios_raw_20261201_192637.jsonl"

OUTPUT_FILE = RESULTS_DIR / "eda_estadisticas.json"

# =====================================================
# CARGA DE DATOS
# =====================================================

df = pd.read_json(INPUT_FILE, lines=True)

print("=" * 70)
print("ANÁLISIS EXPLORATORIO DE DATOS")
print("=" * 70)

print(f"Registros: {len(df)}")
print(f"Columnas: {len(df.columns)}")

print("\nCOLUMNAS DISPONIBLES")
print(df.columns.tolist())

print("\nTIPOS DE DATOS")
print(df.dtypes)

# =====================================================
# CALIDAD DE DATOS
# =====================================================

print("\nVALORES NULOS")
print(df.isnull().sum())

texto = df["texto"].fillna("").astype(str)

textos_vacios = int(texto.str.strip().eq("").sum())

uris_duplicadas = int(df["uri"].duplicated().sum())

textos_duplicados = int(
    texto.str.strip().duplicated().sum()
)

print("\nCALIDAD DE LOS COMENTARIOS")
print(f"Textos vacíos: {textos_vacios}")
print(f"URI duplicadas: {uris_duplicadas}")
print(f"Textos duplicados: {textos_duplicados}")

# =====================================================
# ANÁLISIS DE IDIOMAS
# =====================================================

def normalizar_idiomas(valor):

    if isinstance(valor, list) and valor:
        return valor

    return ["sin_idioma"]


idiomas = (
    df["idiomas"]
    .apply(normalizar_idiomas)
    .explode()
    .value_counts()
)

print("\nDISTRIBUCIÓN DE IDIOMAS DECLARADOS")
print(idiomas)

# =====================================================
# LONGITUD DE LOS COMENTARIOS
# =====================================================

df["cantidad_caracteres"] = texto.str.len()

df["cantidad_palabras"] = (
    texto.str.split().str.len()
)

print("\nESTADÍSTICAS DE CARACTERES")
print(df["cantidad_caracteres"].describe())

print("\nESTADÍSTICAS DE PALABRAS")
print(df["cantidad_palabras"].describe())

# =====================================================
# ELEMENTOS PRESENTES EN EL TEXTO
# =====================================================

con_enlaces = int(
    texto.str.contains(
        r"https?://|www\.",
        regex=True
    ).sum()
)

con_menciones = int(
    texto.str.contains(
        r"(?<!\w)@\w+",
        regex=True
    ).sum()
)

con_hashtags = int(
    texto.str.contains(
        r"(?<!\w)#\w+",
        regex=True
    ).sum()
)

print("\nELEMENTOS PRESENTES EN LOS COMENTARIOS")
print(f"Con enlaces: {con_enlaces}")
print(f"Con menciones: {con_menciones}")
print(f"Con hashtags: {con_hashtags}")

# =====================================================
# ANÁLISIS TEMPORAL
# =====================================================

df["fecha"] = pd.to_datetime(
    df["fecha"],
    errors="coerce",
    utc=True
)

print("\nDISTRIBUCIÓN TEMPORAL")
print(f"Primer comentario: {df['fecha'].min()}")
print(f"Último comentario: {df['fecha'].max()}")

print("\nCOMENTARIOS POR MES")

comentarios_mes = (
    df["fecha"]
    .dt.strftime("%Y-%m")
    .value_counts()
    .sort_index()
)

print(comentarios_mes)

# =====================================================
# PROFUNDIDAD DE LAS CONVERSACIONES
# =====================================================

print("\nCOMENTARIOS POR NIVEL")

niveles = (
    df["nivel"]
    .value_counts()
    .sort_index()
)

print(niveles)

# =====================================================
# MUESTRA ALEATORIA
# =====================================================

print("\nMUESTRA ALEATORIA DE COMENTARIOS")
print("=" * 70)

muestra = df.sample(
    n=min(10, len(df)),
    random_state=42
)

for _, registro in muestra.iterrows():

    print(f"\nComentario: {registro['texto']}")
    print(f"Idiomas: {registro['idiomas']}")
    print(f"Likes: {registro['likes']}")
    print("-" * 70)

# =====================================================
# GUARDAR RESULTADOS DEL EDA
# =====================================================

estadisticas = {

    "archivo_origen": INPUT_FILE.name,

    "total_registros": len(df),

    "textos_vacios": textos_vacios,

    "uris_duplicadas": uris_duplicadas,

    "textos_duplicados": textos_duplicados,

    "idiomas": idiomas.to_dict(),

    "promedio_caracteres": float(
        df["cantidad_caracteres"].mean()
    ),

    "promedio_palabras": float(
        df["cantidad_palabras"].mean()
    ),

    "comentarios_con_enlaces": con_enlaces,

    "comentarios_con_menciones": con_menciones,

    "comentarios_con_hashtags": con_hashtags,

    "fecha_minima": str(df["fecha"].min()),

    "fecha_maxima": str(df["fecha"].max()),

    "comentarios_por_mes": comentarios_mes.to_dict(),

    "comentarios_por_nivel": niveles.to_dict()

}

pd.Series(estadisticas).to_json(
    OUTPUT_FILE,
    force_ascii=False,
    indent=4
)

print("\n" + "=" * 70)
print("EDA FINALIZADO")
print(f"Estadísticas guardadas en: {OUTPUT_FILE}")