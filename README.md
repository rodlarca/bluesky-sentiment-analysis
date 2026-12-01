# Análisis de sentimientos en Bluesky

Proyecto de procesamiento del lenguaje natural (NLP) desarrollado en Python para clasificar comentarios en español, recopilados de conversaciones de Bluesky relacionadas con la inteligencia artificial, en sentimientos positivos, negativos o neutros.

## Descripción general

El proyecto implementa un flujo completo de procesamiento, desde la extracción de datos de redes sociales hasta el preprocesamiento, la clasificación de sentimientos y la evaluación cuantitativa. Utiliza la API oficial de Bluesky, spaCy y el modelo preentrenado RoBERTuito para la clasificación de sentimientos.

## Estructura del proyecto

```text
bluesky-sentiment-analysis/
├── scripts/
│   ├── 01_extraccion.py
│   ├── 02_eda.py
│   ├── 03_preprocesamiento.py
│   ├── 04_clasificacion.py
│   └── 05_evaluacion.py
├── resultados/
│   ├── extraccion_stats_20261201_192637.json
│   ├── eda_estadisticas.json
│   ├── preprocesamiento_stats.json
│   ├── clasificacion_stats.json
│   ├── evaluacion_metricas.json
│   └── matriz_confusion.csv
├── test.py
├── requirements.txt
├── .gitignore
└── README.md
```

El directorio `datos/` se crea localmente durante la extracción. Los comentarios originales, los conjuntos de datos procesados y las credenciales están excluidos del control de versiones.

## Tecnologías utilizadas

| Tecnología | Propósito |
|---|---|
| Python 3.13 | Implementación del flujo de procesamiento |
| AT Protocol / atproto | Acceso a la API de Bluesky |
| pandas | Procesamiento de datos y análisis exploratorio |
| spaCy | Tokenización y lematización en español |
| PyTorch y Transformers | Inferencia del modelo |
| RoBERTuito | Clasificación de sentimientos mediante un modelo preentrenado |
| scikit-learn | Métricas de evaluación y muestreo estratificado |
| python-dotenv | Configuración de credenciales |

## Instalación

Clonar el repositorio e instalar sus dependencias:

```bash
git clone https://github.com/rodlarca/bluesky-sentiment-analysis.git
cd bluesky-sentiment-analysis
python -m pip install -r requirements.txt
python -m spacy download es_core_news_sm
```

El experimento original utilizó spaCy 3.8.14 y `es_core_news_sm` 3.8.0.

Crear un archivo `.env` en la raíz del proyecto:

```dotenv
BLUESKY_USERNAME=tu-usuario.bsky.social
BLUESKY_APP_PASSWORD=tu-contrasena-de-aplicacion
```

Generar una contraseña de aplicación en la [configuración de Bluesky](https://bsky.app/settings/app-passwords). No se requieren permisos de acceso a mensajes directos. Nunca incluir credenciales reales en un commit.

## Ejecución

Ejecutar los scripts desde la raíz del proyecto:

```bash
python scripts/01_extraccion.py
```

El script de extracción genera un archivo JSONL identificado por fecha y hora en `datos/`. Antes de continuar, actualizar la variable `INPUT_FILE` en `scripts/02_eda.py` y `scripts/03_preprocesamiento.py` para que apunte al archivo generado.

```bash
python scripts/02_eda.py
python scripts/03_preprocesamiento.py
python scripts/04_clasificacion.py
```

Para la evaluación, descargar `ia_tweets.csv` desde [IA Tweets Analysis Dataset (Spanish)](https://zenodo.org/records/10821485) y guardarlo en el directorio `datos/`.

```bash
python scripts/05_evaluacion.py
```

La primera ejecución de la clasificación descarga el modelo preentrenado desde Hugging Face. La inferencia admite ejecución en CPU y GPU compatible con CUDA.

## Metodología

1. **Extracción:** búsqueda de publicaciones en español mediante la consulta `inteligencia artificial`, recuperación de respuestas directas y anidadas, y eliminación de registros duplicados mediante su URI.
2. **Análisis exploratorio:** revisión de valores nulos, duplicados, idiomas declarados, longitud de los textos y profundidad de las conversaciones.
3. **Preprocesamiento:** eliminación de registros vacíos, filtrado por idioma español declarado, limpieza de enlaces y menciones, eliminación de textos duplicados, tokenización y lematización mediante spaCy. Se conserva el texto original y elementos relevantes para el análisis de sentimientos, como las negaciones.
4. **Clasificación:** utilización del texto con limpieza mínima como entrada de [RoBERTuito](https://huggingface.co/pysentimiento/robertuito-sentiment-analysis), conservando el contexto lingüístico en lugar de introducir el texto lematizado en el Transformer.
5. **Evaluación:** comparación de las predicciones con las etiquetas de referencia de un conjunto externo de publicaciones de Twitter en español, utilizando una muestra estratificada de 500 registros y la semilla aleatoria 42. No se realiza entrenamiento adicional del modelo.

## Resultados

La extracción original se realizó el 1 de diciembre de 2026.

| Indicador de recopilación de datos | Resultado |
|---|---:|
| Publicaciones únicas recuperadas | 989 |
| Conversaciones procesadas | 199 |
| Conversaciones fallidas | 0 |
| Comentarios únicos recopilados | 689 |
| Respuestas directas | 460 |
| Respuestas anidadas | 229 |
| Comentarios conservados después del preprocesamiento | 627 |
| Porcentaje de conservación | 91,00 % |

### Distribución de sentimientos en Bluesky

| Sentimiento | Comentarios | Porcentaje |
|---|---:|---:|
| Positivo | 64 | 10,21 % |
| Negativo | 310 | 49,44 % |
| Neutro | 253 | 40,35 % |
| **Total** | **627** | **100,00 %** |

Confianza promedio del modelo: **73,65 %**. La confianza no constituye una medida de exactitud de la clasificación.

### Evaluación externa del modelo

| Categoría | Precision | Recall | F1-score | Registros |
|---|---:|---:|---:|---:|
| Positivo | 0,5492 | 0,7444 | 0,6321 | 90 |
| Negativo | 0,4422 | 0,8667 | 0,5856 | 75 |
| Neutro | 0,8658 | 0,5970 | 0,7067 | 335 |
| **Promedio macro** | **0,6191** | **0,7360** | **0,6415** | **500** |
| Promedio ponderado | 0,7453 | 0,6640 | 0,6751 | 500 |

**Exactitud (Accuracy): 66,40 % (332 de 500 predicciones correctas).**

### Matriz de confusión

Las filas representan las etiquetas de referencia y las columnas representan las etiquetas predichas.

| Real / Predicho | Positivo | Negativo | Neutro |
|---|---:|---:|---:|
| Positivo | 67 | 2 | 21 |
| Negativo | 0 | 65 | 10 |
| Neutro | 55 | 80 | 200 |

El modelo obtiene un Recall elevado para el sentimiento negativo, pero asigna frecuentemente etiquetas positivas o negativas a ejemplos cuya etiqueta de referencia es neutra. Un clasificador de referencia que siempre predijera la clase mayoritaria obtendría una exactitud del 67 %, pero un F1-score macro de aproximadamente 0,2675, frente al 0,6415 obtenido por RoBERTuito.

Los resultados agregados están disponibles en el directorio [`resultados/`](resultados/).

## Limitaciones

- Las métricas de evaluación externa miden la concordancia con las etiquetas de referencia del conjunto de datos de Twitter, no la exactitud sobre los comentarios de Bluesky. El procedimiento de etiquetado y la independencia respecto de los datos de entrenamiento del modelo no se han verificado completamente.
- El modelo identifica el sentimiento general del comentario, no necesariamente la postura del usuario respecto de la inteligencia artificial.
- El orden de los resultados de búsqueda de la API, la selección de conversaciones y el filtrado por idioma declarado pueden introducir sesgos de muestreo. Los resultados no son representativos de todos los usuarios de Bluesky.
- Las nuevas extracciones mediante la API pueden devolver comentarios diferentes. La reproducción exacta de los resultados originales de Bluesky requiere el conjunto de datos local original, que no se publica en este repositorio.

## Referencias y recursos

- [Documentación de la API de Bluesky](https://docs.bsky.app/)
- [Modelo RoBERTuito para análisis de sentimientos](https://huggingface.co/pysentimiento/robertuito-sentiment-analysis)
- [Modelos de spaCy en español](https://spacy.io/models/es)
- [IA Tweets Analysis Dataset (Spanish), Zenodo](https://zenodo.org/records/10821485)
- [Métricas de clasificación de scikit-learn](https://scikit-learn.org/stable/modules/model_evaluation.html)

## Contexto académico

Proyecto desarrollado como parte de un diplomado en Inteligencia Artificial, con el propósito de demostrar la aplicación práctica de técnicas de procesamiento del lenguaje natural sobre datos reales de redes sociales.
