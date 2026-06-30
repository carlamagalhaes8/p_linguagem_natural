# EXEMPLO  DE PLN COM NLTK

import nltk
from nltk.corpus import mac_morpho, stopwords
from nltk import bigrams
from pickle import dump, load

# Downloads

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('mac_morpho')
nltk.download('rslp')

# Texto

texto = """
O clássico distópico Admirável Mundo Novo (1932), de Aldous Huxley,
explora uma sociedade em que a servidão é voluntária e os cidadãos
são criados em laboratório. A estabilidade e a felicidade artificial
são mantidas através da divisão de castas, do consumo desenfreado e
do uso do soma, uma droga de controle social.
"""

print("=" * 70)
print("TEXTO ORIGINAL")
print("=" * 70)
print(texto)

# Tokenização

tokens = nltk.word_tokenize(texto, language="portuguese")

print("\n" + "=" * 70)
print("TOKENS")
print("=" * 70)
print(tokens)

# Remoção de Stopwords

stop_words = stopwords.words("portuguese")

tokens_sem_stop = [
    palavra
    for palavra in tokens
    if palavra.lower() not in stop_words and palavra.isalpha()
]

print("\n" + "=" * 70)
print("TOKENS SEM STOPWORDS")
print("=" * 70)
print(tokens_sem_stop)

# Stemming

stemmer = nltk.stem.RSLPStemmer()

stems = [stemmer.stem(palavra) for palavra in tokens_sem_stop]

print("\n" + "=" * 70)
print("STEMMING")
print("=" * 70)

for palavra, radical in zip(tokens_sem_stop, stems):
    print(f"{palavra:20} -> {radical}")

# Bigramas

print("\n" + "=" * 70)
print("BIGRAMAS")
print("=" * 70)

for bigrama in bigrams(tokens_sem_stop):
    print(bigrama)

# Construção do Tagger

print("\n" + "=" * 70)
print("TREINANDO TAGGER")
print("=" * 70)

sentencas = mac_morpho.tagged_sents()

# Tagger padrão
t0 = nltk.DefaultTagger("N")

# Unigram
t1 = nltk.UnigramTagger(
    sentencas,
    backoff=t0
)

# Bigram
t2 = nltk.BigramTagger(
    sentencas,
    backoff=t1
)

# Trigram
t3 = nltk.TrigramTagger(
    sentencas,
    backoff=t2
)

print("Tagger treinado com sucesso!")

# POS Tagging

resultado = t3.tag(tokens)

print("\n" + "=" * 70)
print("POS TAGGING")
print("=" * 70)

for palavra, classe in resultado:
    print(f"{palavra:25} {classe}")

# Salvando o modelo

with open("tagger.pkl", "wb") as arquivo:
    dump(t3, arquivo)

print("\nModelo salvo como tagger.pkl")

# Carregando o modelo


with open("tagger.pkl", "rb") as arquivo:
    modelo = load(arquivo)

print("Modelo carregado com sucesso!")

# Testando o modelo novamente

print("\n" + "=" * 70)
print("TESTE DO MODELO CARREGADO")
print("=" * 70)

novo_texto = """
O clássico distópico Admirável Mundo Novo apresenta uma crítica ao
controle social e ao consumo excessivo.
"""

novo_tokens = nltk.word_tokenize(
    novo_texto,
    language="portuguese"
)

novo_resultado = modelo.tag(novo_tokens)

for palavra, classe in novo_resultado:
    print(f"{palavra:25} {classe}")

