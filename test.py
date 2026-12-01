import os
import time
from dotenv import load_dotenv
from atproto import Client

load_dotenv()

client = Client()

profile = client.login(
    os.getenv("BLUESKY_USERNAME"),
    os.getenv("BLUESKY_APP_PASSWORD")
)

print(f"Conectado como: {profile.handle}")

# Configuración de la búsqueda
QUERY = "inteligencia artificial"
LANG = "es"
LIMIT = 100
PAGES = 2

posts = {}
cursor = None

# Obtener publicaciones mediante paginación
for page in range(PAGES):

    params = {
        "q": QUERY,
        "lang": LANG,
        "limit": LIMIT,
        "sort": "top"
    }

    if cursor:
        params["cursor"] = cursor

    response = client.app.bsky.feed.search_posts(params)

    print(f"\nPágina: {page + 1}")
    print(f"Publicaciones obtenidas: {len(response.posts)}")

    for post in response.posts:
        posts[post.uri] = post

    cursor = response.cursor

    print(f"Cursor disponible: {bool(cursor)}")

    if not cursor:
        break

    time.sleep(1)

# Ordenar publicaciones por cantidad de respuestas
posts = sorted(
    posts.values(),
    key=lambda post: post.reply_count or 0,
    reverse=True
)

# Estadísticas generales
posts_con_respuestas = [
    post for post in posts
    if (post.reply_count or 0) > 0
]

print("\n" + "=" * 80)
print("ESTADÍSTICAS DE PUBLICACIONES")
print("=" * 80)

print(f"Publicaciones únicas: {len(posts)}")
print(f"Publicaciones con respuestas: {len(posts_con_respuestas)}")
print(f"Publicaciones sin respuestas: {len(posts) - len(posts_con_respuestas)}")
print(f"Respuestas registradas: {sum(p.reply_count or 0 for p in posts)}")

# Función recursiva para obtener respuestas anidadas
def extraer_respuestas(thread, nivel=1):

    comentarios = []

    for reply in getattr(thread, "replies", None) or []:

        post = getattr(reply, "post", None)

        if post is None:
            continue

        comentarios.append({
            "uri": post.uri,
            "texto": post.record.text,
            "fecha": post.record.created_at,
            "nivel": nivel,
            "likes": post.like_count or 0,
            "idiomas": getattr(post.record, "langs", None)
        })

        comentarios.extend(
            extraer_respuestas(reply, nivel + 1)
        )

    return comentarios


# Explorar las 10 publicaciones con más respuestas
comentarios = {}

for post in posts_con_respuestas[:10]:

    print("\n" + "=" * 80)
    print(f"PUBLICACIÓN: {post.record.text}")
    print(f"Fecha: {post.record.created_at}")
    print(f"URI: {post.uri}")
    print(f"Likes: {post.like_count}")
    print(f"Respuestas registradas: {post.reply_count}")

    try:

        response = client.app.bsky.feed.get_post_thread({
            "uri": post.uri,
            "depth": 5,
            "parent_height": 0
        })

        respuestas = extraer_respuestas(response.thread)

        print(f"Respuestas recuperadas: {len(respuestas)}")

        for comentario in respuestas:

            comentarios[comentario["uri"]] = comentario

            print(
                f"[Nivel {comentario['nivel']}] "
                f"{comentario['texto']}"
            )

        time.sleep(1)

    except Exception as e:
        print(f"Error obteniendo respuestas: {e}")

# Resumen final
print("\n" + "=" * 80)
print("RESUMEN FINAL")
print("=" * 80)

print(f"Publicaciones únicas: {len(posts)}")
print(f"Publicaciones con respuestas: {len(posts_con_respuestas)}")
print(f"Comentarios únicos extraídos: {len(comentarios)}")

print(
    f"Respuestas directas: "
    f"{sum(c['nivel'] == 1 for c in comentarios.values())}"
)

print(
    f"Respuestas anidadas: "
    f"{sum(c['nivel'] > 1 for c in comentarios.values())}"
)