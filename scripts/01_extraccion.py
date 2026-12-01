import os
import json
import time

from pathlib import Path
from datetime import datetime, timezone

from dotenv import load_dotenv
from atproto import Client


# =====================================================
# CONFIGURACIÓN
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "datos"
RESULTS_DIR = BASE_DIR / "resultados"

DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

load_dotenv(BASE_DIR / ".env")

QUERY = "inteligencia artificial"
LANG = "es"

LIMIT = 100
MAX_PAGES = 10
DEPTH = 5

REQUEST_DELAY = 1
MAX_RETRIES = 3

RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

OUTPUT_FILE = DATA_DIR / f"comentarios_raw_{RUN_ID}.jsonl"
STATS_FILE = RESULTS_DIR / f"extraccion_stats_{RUN_ID}.json"


# =====================================================
# AUTENTICACIÓN
# =====================================================

def conectar():

    username = os.getenv("BLUESKY_USERNAME")
    password = os.getenv("BLUESKY_APP_PASSWORD")

    if not username or not password:
        raise ValueError("Credenciales no configuradas")

    client = Client()

    profile = client.login(username, password)

    print(f"Conectado como: {profile.handle}")

    return client


# =====================================================
# CONTROL DE REINTENTOS
# =====================================================

def ejecutar_consulta(funcion, params):

    for intento in range(1, MAX_RETRIES + 1):

        try:

            resultado = funcion(params)

            time.sleep(REQUEST_DELAY)

            return resultado

        except Exception as error:

            print(
                f"Error en intento "
                f"{intento}/{MAX_RETRIES}: {error}"
            )

            if intento == MAX_RETRIES:
                raise

            time.sleep(10 * intento)


# =====================================================
# BÚSQUEDA DE PUBLICACIONES
# =====================================================

def buscar_publicaciones(client):

    publicaciones = {}

    cursor = None
    cursores = set()

    for pagina in range(1, MAX_PAGES + 1):

        params = {
            "q": QUERY,
            "lang": LANG,
            "limit": LIMIT,
            "sort": "top"
        }

        if cursor:
            params["cursor"] = cursor

        response = ejecutar_consulta(
            client.app.bsky.feed.search_posts,
            params
        )

        for post in response.posts:

            publicaciones[post.uri] = post

        print(
            f"Página {pagina}/{MAX_PAGES} | "
            f"Publicaciones únicas: {len(publicaciones)}"
        )

        cursor = response.cursor

        if not cursor or cursor in cursores:
            break

        if not response.posts:
            break

        cursores.add(cursor)

    return list(publicaciones.values())


# =====================================================
# EXTRACCIÓN RECURSIVA DE COMENTARIOS
# =====================================================

def extraer_comentarios(
    thread,
    conversation_uri,
    parent_uri,
    nivel=1
):

    comentarios = []

    replies = getattr(thread, "replies", None) or []

    for reply in replies:

        post = getattr(reply, "post", None)

        if post is None:
            continue

        record = post.record

        referencia = getattr(record, "reply", None)

        root = getattr(referencia, "root", None)
        parent = getattr(referencia, "parent", None)

        comentario = {

            "uri": post.uri,

            "root_uri": getattr(
                root, "uri", conversation_uri
            ),

            "parent_uri": getattr(
                parent, "uri", parent_uri
            ),

            "conversation_uri": conversation_uri,

            "texto": record.text,

            "fecha": record.created_at,

            "nivel": nivel,

            "likes": post.like_count or 0,

            "idiomas": getattr(
                record, "langs", None
            ) or [],

            "query": QUERY,

            "fecha_extraccion": datetime.now(
                timezone.utc
            ).isoformat()
        }

        comentarios.append(comentario)

        # Recuperar las respuestas del comentario actual
        comentarios.extend(
            extraer_comentarios(
                reply,
                conversation_uri,
                post.uri,
                nivel + 1
            )
        )

    return comentarios


# =====================================================
# RECOPILACIÓN Y ALMACENAMIENTO
# =====================================================

def recopilar_comentarios(client, publicaciones):

    publicaciones = [

        post for post in publicaciones

        if (post.reply_count or 0) > 0
    ]

    publicaciones.sort(
        key=lambda post: post.reply_count or 0,
        reverse=True
    )

    comentarios_unicos = set()

    estadisticas = {
        "publicaciones_con_respuestas": len(publicaciones),
        "conversaciones_procesadas": 0,
        "conversaciones_fallidas": 0,
        "comentarios_unicos": 0,
        "comentarios_duplicados": 0,
        "respuestas_directas": 0,
        "respuestas_anidadas": 0,
        "errores": []
    }

    total = len(publicaciones)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as archivo:

        for indice, post in enumerate(publicaciones, start=1):

            try:

                response = ejecutar_consulta(

                    client.app.bsky.feed.get_post_thread,

                    {
                        "uri": post.uri,
                        "depth": DEPTH,
                        "parent_height": 0
                    }
                )

                comentarios = extraer_comentarios(
                    response.thread,
                    post.uri,
                    post.uri
                )

                nuevos = 0

                for comentario in comentarios:

                    uri = comentario["uri"]

                    if uri in comentarios_unicos:

                        estadisticas["comentarios_duplicados"] += 1

                        continue

                    archivo.write(
                        json.dumps(
                            comentario,
                            ensure_ascii=False
                        ) + "\n"
                    )

                    comentarios_unicos.add(uri)

                    nuevos += 1

                    if comentario["nivel"] == 1:

                        estadisticas["respuestas_directas"] += 1

                    else:

                        estadisticas["respuestas_anidadas"] += 1

                archivo.flush()

                estadisticas["conversaciones_procesadas"] += 1

                print(
                    f"[{indice}/{total}] "
                    f"Nuevos: {nuevos} | "
                    f"Acumulados: {len(comentarios_unicos)}"
                )

            except Exception as error:

                estadisticas["conversaciones_fallidas"] += 1

                estadisticas["errores"].append({
                    "uri": post.uri,
                    "error": str(error)
                })

                print(f"Error procesando conversación: {error}")

    estadisticas["comentarios_unicos"] = len(
        comentarios_unicos
    )

    return estadisticas


# =====================================================
# PROGRAMA PRINCIPAL
# =====================================================

def main():

    inicio = time.monotonic()

    client = conectar()

    publicaciones = buscar_publicaciones(client)

    estadisticas = recopilar_comentarios(
        client,
        publicaciones
    )

    estadisticas.update({

        "run_id": RUN_ID,

        "query": QUERY,

        "idioma_busqueda": LANG,

        "profundidad": DEPTH,

        "publicaciones_unicas": len(publicaciones),

        "fecha_extraccion": datetime.now(
            timezone.utc
        ).isoformat(),

        "duracion_segundos": round(
            time.monotonic() - inicio, 2
        ),

        "archivo_datos": OUTPUT_FILE.name
    })

    with open(STATS_FILE, "w", encoding="utf-8") as archivo:

        json.dump(
            estadisticas,
            archivo,
            ensure_ascii=False,
            indent=4
        )

    print("\n" + "=" * 70)
    print("RESUMEN FINAL DE EXTRACCIÓN")
    print("=" * 70)

    for clave, valor in estadisticas.items():

        if clave != "errores":
            print(f"{clave}: {valor}")

    print(f"\nDataset: {OUTPUT_FILE}")
    print(f"Estadísticas: {STATS_FILE}")


if __name__ == "__main__":

    main()