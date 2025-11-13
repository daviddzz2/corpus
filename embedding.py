from sentence_transformers import SentenceTransformer
from numpy import dot
from numpy.linalg import norm

corpus = [
    "La programación dinámica es una técnica de optimización",
    "El algoritmo de Dijkstra encuentra el camino más corto en un grafo",
    "Los árboles binarios de búsqueda permiten búsquedas eficientes",
    "Los grafos dirigidos pueden tener ciclos",
    "Python es un lenguaje de programación popular para inteligencia artificial"
]

modelo = SentenceTransformer('all-MiniLM-L6-v2')
corpus_embeddings = modelo.encode(corpus)

print(f"Forma de los embeddings: {corpus_embeddings.shape}")

def similitud_coseno(vec1, vec2):
    return dot(vec1, vec2) / (norm(vec1) * norm(vec2))

similitud = similitud_coseno(corpus_embeddings[0], corpus_embeddings[1])
print(f"Similitud entre la frase 1 y la frase 2: {similitud}")
