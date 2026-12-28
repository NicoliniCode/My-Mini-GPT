"""
MINI SHAKESPEARE: um pequeno modelo de linguagem treinado do zero.

É a mesma ideia central dos grandes modelos (um Transformer que prevê o próximo
pedaço de texto), só que pequena o bastante para rodar num computador comum.

Para ver tudo com gráficos, abra o notebook mini_gpt_colab.ipynb no Google Colab.
Este arquivo guarda o modelo que o notebook usa e também roda sozinho:

Instalar (uma vez só):
    pip install torch

Usar:
    python mini_shakespeare.py ver        mostra como o texto vira números (segundos)
    python mini_shakespeare.py treinar    treina o modelo e salva em modelo.pt
    python mini_shakespeare.py gerar      escreve texto com o modelo já treinado

Opções:
    python mini_shakespeare.py treinar --passos 5000
    python mini_shakespeare.py treinar --texto meu_livro.txt
    python mini_shakespeare.py gerar --inicio "ROMEO:" --temperatura 0.5
"""

import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F

PASTA = Path(__file__).resolve().parent
ARQUIVO_TEXTO = PASTA / "dados" / "shakespeare.txt"
ARQUIVO_MODELO = PASTA / "modelo.pt"

# Tamanho do modelo. Aumentar deixa o texto melhor e o treino mais lento.
CONTEXTO = 64        # quantos caracteres o modelo enxerga para trás
DIMENSAO = 128       # quantos números representam cada caractere
CABECAS = 4          # quantas "atenções" trabalham em paralelo em cada bloco
CAMADAS = 4          # quantos blocos são empilhados
DROPOUT = 0.1        # desliga 10% dos sinais no treino, para dificultar decorar

# Ritmo do treino.
LOTE = 32            # quantos trechos de texto são estudados por passo
TAXA = 1e-3          # tamanho de cada ajuste nos pesos

APARELHO = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# PARTE 1: A BASE DE TEXTO
# O computador só faz conta com números. Aqui cada caractere ganha um número.
# Modelos grandes usam pedaços de palavras (tokens) em vez de letras.
# ---------------------------------------------------------------------------

def carregar_texto(caminho=None):
    return Path(caminho or ARQUIVO_TEXTO).read_text(encoding="utf-8")


def codificar(texto, vocabulario):
    """Texto -> lista de números."""
    numero_de = {letra: i for i, letra in enumerate(vocabulario)}
    return [numero_de[letra] for letra in texto]


def decodificar(numeros, vocabulario):
    """Lista de números -> texto."""
    return "".join(vocabulario[n] for n in numeros)


def sortear_lote(dados):
    """Sorteia trechos do texto. A resposta certa é o mesmo trecho, uma letra à frente."""
    inicios = torch.randint(len(dados) - CONTEXTO, (LOTE,)).tolist()
    entrada = torch.stack([dados[i:i + CONTEXTO] for i in inicios])
    resposta = torch.stack([dados[i + 1:i + CONTEXTO + 1] for i in inicios])
    return entrada.to(APARELHO), resposta.to(APARELHO)


# ---------------------------------------------------------------------------
# PARTE 2: O MODELO (um Transformer, a arquitetura por trás dos GPTs)
# ---------------------------------------------------------------------------

class Atencao(nn.Module):
    """Cada letra olha para as anteriores e decide quais importam para ela."""

    def __init__(self):
        super().__init__()
        self.pergunta = nn.Linear(DIMENSAO, DIMENSAO, bias=False)  # "o que eu procuro?"
        self.chave = nn.Linear(DIMENSAO, DIMENSAO, bias=False)     # "o que eu tenho?"
        self.valor = nn.Linear(DIMENSAO, DIMENSAO, bias=False)     # "o que eu entrego?"
        self.saida = nn.Linear(DIMENSAO, DIMENSAO)
        self.dropout = nn.Dropout(DROPOUT)
        # Máscara em triângulo: proíbe olhar para as letras do futuro.
        self.register_buffer("mascara", torch.tril(torch.ones(CONTEXTO, CONTEXTO)))
        self.ultimos_pesos = None  # guardado só para o gráfico de atenção

    def forward(self, x):
        lote, tempo, _ = x.shape

        def dividir(t):  # separa os números entre as cabeças de atenção
            return t.view(lote, tempo, CABECAS, DIMENSAO // CABECAS).transpose(1, 2)

        q, k, v = dividir(self.pergunta(x)), dividir(self.chave(x)), dividir(self.valor(x))

        # Compara cada pergunta com cada chave: nota alta = letra relevante.
        notas = q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1])
        notas = notas.masked_fill(self.mascara[:tempo, :tempo] == 0, float("-inf"))
        pesos = F.softmax(notas, dim=-1)  # notas viram porcentagens
        if not self.training:
            self.ultimos_pesos = pesos.detach()
        pesos = self.dropout(pesos)

        # Mistura os valores conforme as porcentagens e junta as cabeças de volta.
        junto = (pesos @ v).transpose(1, 2).reshape(lote, tempo, DIMENSAO)
        return self.dropout(self.saida(junto))


class Bloco(nn.Module):
    """Primeiro as letras trocam informação (atenção), depois cada uma processa o que recebeu."""

    def __init__(self):
        super().__init__()
        self.norma1 = nn.LayerNorm(DIMENSAO)
        self.atencao = Atencao()
        self.norma2 = nn.LayerNorm(DIMENSAO)
        self.rede = nn.Sequential(
            nn.Linear(DIMENSAO, 4 * DIMENSAO),
            nn.GELU(),
            nn.Linear(4 * DIMENSAO, DIMENSAO),
            nn.Dropout(DROPOUT),
        )

    def forward(self, x):
        x = x + self.atencao(self.norma1(x))
        x = x + self.rede(self.norma2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, tamanho_vocabulario):
        super().__init__()
        self.letra = nn.Embedding(tamanho_vocabulario, DIMENSAO)  # qual é a letra
        self.posicao = nn.Embedding(CONTEXTO, DIMENSAO)           # em que lugar ela está
        self.blocos = nn.Sequential(*[Bloco() for _ in range(CAMADAS)])
        self.norma = nn.LayerNorm(DIMENSAO)
        self.final = nn.Linear(DIMENSAO, tamanho_vocabulario)     # nota para cada próxima letra
        self.apply(self._iniciar)

    @staticmethod
    def _iniciar(modulo):
        """Os pesos começam como números aleatórios pequenos: o modelo não sabe nada."""
        if isinstance(modulo, (nn.Linear, nn.Embedding)):
            nn.init.normal_(modulo.weight, std=0.02)
        if isinstance(modulo, nn.Linear) and modulo.bias is not None:
            nn.init.zeros_(modulo.bias)

    def forward(self, entrada, resposta=None):
        lugares = torch.arange(entrada.shape[1], device=entrada.device)
        x = self.letra(entrada) + self.posicao(lugares)
        notas = self.final(self.norma(self.blocos(x)))
        if resposta is None:
            return notas, None
        # Erro: alto quando o modelo deu pouca chance para a letra que era a certa.
        erro = F.cross_entropy(notas.flatten(0, 1), resposta.flatten())
        return notas, erro


# ---------------------------------------------------------------------------
# PARTE 3: ESCREVER
# O modelo só sabe prever a próxima letra. Para escrever, repetimos isso.
# ---------------------------------------------------------------------------

@torch.no_grad()
def prever_proxima(modelo, vocabulario, texto):
    """A chance que o modelo dá para cada caractere ser o próximo, em ordem do vocabulário."""
    estava_treinando = modelo.training
    modelo.eval()
    numeros = torch.tensor([codificar(texto, vocabulario)[-CONTEXTO:]], device=APARELHO)
    chances = F.softmax(modelo(numeros)[0][0, -1], dim=-1)
    modelo.train(estava_treinando)
    return chances.tolist()


@torch.no_grad()
def escrever(modelo, vocabulario, inicio="\n", quantidade=300, temperatura=0.8, parar_em=None):
    """Continua o texto. Se parar_em for dado, para quando o modelo escrever esse trecho."""
    estava_treinando = modelo.training
    modelo.eval()
    numeros = torch.tensor([codificar(inicio, vocabulario)], device=APARELHO)
    for _ in range(quantidade):
        notas, _ = modelo(numeros[:, -CONTEXTO:])
        # Temperatura baixa: escolhas seguras. Temperatura alta: mais ousadas.
        chances = F.softmax(notas[:, -1] / temperatura, dim=-1)
        proxima = torch.multinomial(chances, 1)
        numeros = torch.cat([numeros, proxima], dim=1)
        if parar_em:
            novo = decodificar(numeros[0, len(inicio):].tolist(), vocabulario)
            if parar_em in novo:
                break
    modelo.train(estava_treinando)
    return decodificar(numeros[0].tolist(), vocabulario)


# ---------------------------------------------------------------------------
# PARTE 4: TREINAR
# Repetir muitas vezes: prever, medir o erro, ajustar os pesos um pouquinho.
# ---------------------------------------------------------------------------

@torch.no_grad()
def medir_erro(modelo, dados, vezes=40):
    modelo.eval()
    media = sum(modelo(*sortear_lote(dados))[1].item() for _ in range(vezes)) / vezes
    modelo.train()
    return media


def preparar(caminho=None):
    """Lê o texto e separa 90% para estudar e 10% para a prova, que o treino nunca vê."""
    texto = carregar_texto(caminho)
    vocabulario = sorted(set(texto))
    dados = torch.tensor(codificar(texto, vocabulario))
    corte = int(0.9 * len(dados))
    estudo, prova = dados[:corte], dados[corte:]
    if len(prova) <= CONTEXTO:
        raise SystemExit("Esse texto é curto demais. Use um com pelo menos alguns milhares "
                         "de letras (o ideal é perto de 1 milhão).")
    return texto, vocabulario, estudo, prova


def treinar(modelo, estudo, prova, passos=3000, avaliacoes=8, ao_avaliar=None):
    """Treina o modelo. A cada avaliação chama ao_avaliar(passo, erro_estudo, erro_prova)."""
    otimizador = torch.optim.AdamW(modelo.parameters(), lr=TAXA)
    intervalo = max(1, passos // avaliacoes)
    modelo.train()
    if ao_avaliar:
        ao_avaliar(0, medir_erro(modelo, estudo), medir_erro(modelo, prova))

    for passo in range(1, passos + 1):
        entrada, resposta = sortear_lote(estudo)
        _, erro = modelo(entrada, resposta)      # 1. prever e medir o erro
        otimizador.zero_grad(set_to_none=True)
        erro.backward()                          # 2. descobrir a culpa de cada peso
        otimizador.step()                        # 3. ajustar cada peso um pouquinho

        if ao_avaliar and (passo % intervalo == 0 or passo == passos):
            ao_avaliar(passo, medir_erro(modelo, estudo), medir_erro(modelo, prova))
    modelo.eval()


def salvar(modelo, vocabulario, caminho=ARQUIVO_MODELO):
    torch.save({"pesos": modelo.state_dict(), "vocabulario": vocabulario}, caminho)


# ---------------------------------------------------------------------------
# PARTE 5: OS COMANDOS DO TERMINAL
# ---------------------------------------------------------------------------

def comando_treinar(args):
    texto, vocabulario, estudo, prova = preparar(args.texto)
    modelo = MiniGPT(len(vocabulario)).to(APARELHO)
    pesos = sum(p.numel() for p in modelo.parameters())
    print(f"Texto: {len(texto):,} caracteres, {len(vocabulario)} diferentes")
    print(f"Modelo: {pesos:,} pesos ajustáveis, rodando em: {APARELHO}")
    print(f"Erro esperado de um chute cego: {math.log(len(vocabulario)):.2f}")
    comeco = time.time()

    def mostrar(passo, erro_estudo, erro_prova):
        print(f"\n=== passo {passo}/{args.passos} | erro no estudo {erro_estudo:.2f} | "
              f"erro na prova {erro_prova:.2f} | {time.time() - comeco:.0f}s ===")
        print(escrever(modelo, vocabulario, quantidade=150))

    treinar(modelo, estudo, prova, args.passos, ao_avaliar=mostrar)
    salvar(modelo, vocabulario)
    print(f"\nModelo salvo em {ARQUIVO_MODELO}")
    print("Agora experimente: python mini_shakespeare.py gerar")


def comando_gerar(args):
    if not ARQUIVO_MODELO.exists():
        raise SystemExit("Ainda não há modelo. Rode antes: python mini_shakespeare.py treinar")
    salvo = torch.load(ARQUIVO_MODELO, map_location=APARELHO, weights_only=True)
    vocabulario = salvo["vocabulario"]
    desconhecidas = sorted(set(args.inicio) - set(vocabulario))
    if desconhecidas:
        raise SystemExit(f"O modelo nunca viu estes caracteres: {' '.join(desconhecidas)}")
    modelo = MiniGPT(len(vocabulario)).to(APARELHO)
    modelo.load_state_dict(salvo["pesos"])
    print(escrever(modelo, vocabulario, args.inicio or "\n", args.quantidade, args.temperatura))


def comando_ver(args):
    """Mostra a base de texto por dentro, sem treinar nada."""
    texto = carregar_texto(args.texto)
    vocabulario = sorted(set(texto))
    print("1) O texto original começa assim:\n")
    print(texto[:120])
    print(f"\n2) São {len(texto):,} caracteres, mas só {len(vocabulario)} diferentes:\n")
    print(repr("".join(vocabulario)))
    amostra = texto[:12]
    print("\n3) Cada um vira um número (a posição dele na lista acima):\n")
    for letra, numero in zip(amostra, codificar(amostra, vocabulario)):
        print(f"   {letra!r:6} -> {numero}")
    print("\n4) O texto vira exercícios de 'qual é a próxima letra?':\n")
    for i in range(1, len(amostra)):
        print(f"   vendo {amostra[:i]!r:15} a resposta certa é {amostra[i]!r}")
    print("\nTreinar é repetir esse exercício até errar cada vez menos.")


def positivo(tipo):
    def converter(valor):
        numero = tipo(valor)
        if numero <= 0:
            raise argparse.ArgumentTypeError("precisa ser maior que zero")
        return numero
    return converter


def principal():
    leitor = argparse.ArgumentParser(description="Mini modelo de linguagem para estudo")
    leitor.add_argument("acao", choices=["ver", "treinar", "gerar"])
    leitor.add_argument("--texto", help="arquivo .txt (UTF-8) para usar no lugar de Shakespeare")
    leitor.add_argument("--passos", type=positivo(int), default=3000)
    leitor.add_argument("--inicio", default="\n", help="começo do texto a ser gerado")
    leitor.add_argument("--quantidade", type=positivo(int), default=500)
    leitor.add_argument("--temperatura", type=positivo(float), default=0.8)
    args = leitor.parse_args()
    comandos = {"ver": comando_ver, "treinar": comando_treinar, "gerar": comando_gerar}
    comandos[args.acao](args)


if __name__ == "__main__":
    principal()
