"""Os desenhos usados no notebook. Aqui não há IA, só gráficos e caixas de texto."""

import html
import math
import unicodedata

import matplotlib.pyplot as plt
import torch
from IPython.display import HTML, clear_output, display
from matplotlib.colors import LinearSegmentedColormap

import mini_shakespeare as ms

AZUL, LARANJA = "#257de0", "#f47230"
TINTA, TINTA_LEVE, GRADE, EIXO = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
AZUIS = LinearSegmentedColormap.from_list("azuis", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"])

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "text.color": TINTA, "axes.labelcolor": TINTA_LEVE, "axes.edgecolor": EIXO,
    "xtick.color": TINTA_LEVE, "ytick.color": TINTA_LEVE,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 12, "font.size": 10,
})

CAIXA = ("background:#fff;color:#191919;border:1px solid #c2c2c2;border-radius:8px;"
         "padding:16px;max-width:820px;line-height:1.7;")


def nome(letra):
    """Dá um nome visível aos caracteres que não aparecem na tela."""
    return {" ": "espaço", "\n": "nova linha"}.get(letra, letra)


def _mostrar(figura):
    display(figura)
    plt.close(figura)


def texto_em_numeros(frase, vocabulario):
    """Cada letra da frase em cima, o número dela embaixo."""
    numeros = ms.codificar(frase, vocabulario)
    figura, eixo = plt.subplots(figsize=(max(6, len(frase) * 0.6), 1.9))
    for i, (letra, numero) in enumerate(zip(frase, numeros)):
        eixo.add_patch(plt.Rectangle((i + 0.04, 1), 0.92, 0.9, color="#cce3fd"))
        eixo.text(i + 0.5, 1.45, letra if letra.strip() else "␣", ha="center", va="center",
                  fontsize=16, fontfamily="DejaVu Sans Mono")
        eixo.text(i + 0.5, 0.5, str(numero), ha="center", va="center", fontsize=12)
    eixo.set(xlim=(0, len(frase)), ylim=(0, 2), title="Como o computador lê a frase")
    eixo.axis("off")
    _mostrar(figura)


def _barras_proxima(eixo, chances, vocabulario, certa=None, quantas=6):
    """As letras que o modelo acha mais prováveis, da maior para a menor."""
    melhores = sorted(range(len(chances)), key=lambda i: -chances[i])[:quantas]
    valores = [100 * chances[i] for i in melhores]
    rotulos = [nome(vocabulario[i]) + (" (certa)" if vocabulario[i] == certa else "")
               for i in melhores]
    cores = [LARANJA if vocabulario[i] == certa else AZUL for i in melhores]
    eixo.barh(range(quantas), valores, color=cores, height=0.6)
    for i, valor in enumerate(valores):
        eixo.text(valor + 2, i, f"{valor:.0f}%", va="center")
    eixo.set_yticks(range(quantas), rotulos)
    eixo.tick_params(axis="y", length=0, labelcolor=TINTA)
    eixo.invert_yaxis()
    eixo.set_xlim(0, 115)
    eixo.set_xticks([])
    eixo.spines[["bottom"]].set_visible(False)


def proxima_letra(modelo, vocabulario, texto):
    figura, eixo = plt.subplots(figsize=(7, 3))
    _barras_proxima(eixo, ms.prever_proxima(modelo, vocabulario, texto), vocabulario)
    eixo.set_title(f"Depois de “{texto}”, o modelo aposta em:")
    _mostrar(figura)


class PainelDeTreino:
    """Redesenha o painel a cada avaliação, para ver o modelo aprendendo ao vivo."""

    def __init__(self, modelo, vocabulario, passos, frase="My lord, I will spea", certa="k"):
        self.modelo, self.vocabulario, self.passos = modelo, vocabulario, passos
        self.frase, self.certa = frase, certa
        self.historico = []   # (passo, erro no estudo, erro na prova)
        self.amostras = []    # (passo, texto escrito naquele momento)

    def __call__(self, passo, erro_estudo, erro_prova):
        self.historico.append((passo, erro_estudo, erro_prova))
        amostra = ms.escrever(self.modelo, self.vocabulario, quantidade=160).strip()
        self.amostras.append((passo, amostra))

        figura, (esquerda, direita) = plt.subplots(1, 2, figsize=(12, 4), width_ratios=[3, 2])
        self._curva(esquerda)
        _barras_proxima(direita, ms.prever_proxima(self.modelo, self.vocabulario, self.frase),
                        self.vocabulario, self.certa)
        direita.set_title(f"Qual letra vem depois de “{self.frase}”?")
        figura.tight_layout(w_pad=4)

        clear_output(wait=True)
        _mostrar(figura)
        display(HTML(f'<div style="{CAIXA}"><b>O que ele escreve no passo {passo} '
                     f'de {self.passos}</b><pre style="color:#191919;background:#fff;'
                     f'white-space:pre-wrap;margin:8px 0 0">{html.escape(amostra)}</pre></div>'))

    def _curva(self, eixo):
        passos, estudo, prova = zip(*self.historico)
        chute = math.log(len(self.vocabulario))
        eixo.axhline(chute, color=TINTA_LEVE, linewidth=1, linestyle="--")
        eixo.text(self.passos, chute + 0.08, "chutando às cegas", ha="right", color=TINTA_LEVE)
        eixo.plot(passos, estudo, color=AZUL, linewidth=2, marker="o", markersize=5,
                  label="no texto que ele estuda")
        eixo.plot(passos, prova, color=LARANJA, linewidth=2, marker="o", markersize=5,
                  label="na prova (texto que ele nunca viu)")
        eixo.set(xlim=(-self.passos * 0.02, self.passos * 1.02), ylim=(0, chute + 0.6),
                 xlabel="passos de treino", title="O erro cai enquanto ele estuda")
        eixo.grid(axis="y", color=GRADE)
        eixo.set_axisbelow(True)
        eixo.legend(frameon=False, loc="lower left")


def antes_e_depois(painel):
    """O texto escrito no começo, no meio e no fim do treino, lado a lado."""
    escolhidas = [painel.amostras[0], painel.amostras[len(painel.amostras) // 2],
                  painel.amostras[-1]]
    colunas = "".join(
        f'<div style="flex:1;min-width:200px"><b>Passo {passo}</b>'
        f'<pre style="color:#191919;background:#fff;white-space:pre-wrap;overflow-wrap:anywhere;margin:8px 0 0">'
        f'{html.escape(texto)}</pre></div>' for passo, texto in escolhidas)
    display(HTML(f'<div style="{CAIXA}max-width:1000px;display:flex;flex-wrap:wrap;gap:24px">'
                 f'{colunas}</div>'))


@torch.no_grad()
def corrigir_prova(modelo, vocabulario, prova, tamanho=240, vezes=40):
    """Compara o palpite do modelo com a letra que realmente vem no texto."""
    modelo.eval()
    acertos = total = 0
    for _ in range(vezes):
        entrada, resposta = ms.sortear_lote(prova)
        acertos += (modelo(entrada)[0].argmax(-1) == resposta).sum().item()
        total += resposta.numel()
    comum = torch.bincount(prova).max().item() / len(prova)

    # Um trecho corrigido letra por letra.
    inicio = ms.CONTEXTO
    pedacos = []
    for i in range(inicio, inicio + tamanho):
        contexto = prova[i - ms.CONTEXTO:i].unsqueeze(0).to(ms.APARELHO)
        palpite = modelo(contexto)[0][0, -1].argmax().item()
        letra = vocabulario[prova[i].item()]
        visivel = "↵<br>" if letra == "\n" else html.escape(letra)
        if palpite == prova[i].item():
            pedacos.append(f'<span style="background:#cce3fd">{visivel}</span>')
        else:
            dica = html.escape(f"ele apostou em: {nome(vocabulario[palpite])}", quote=True)
            pedacos.append(f'<span title="{dica}" style="border-bottom:3px solid {LARANJA}">'
                           f'{visivel}</span>')

    display(HTML(
        f'<div style="{CAIXA}"><div style="font-size:32px;font-weight:600;line-height:1.2">'
        f'{100 * acertos / total:.0f}% de acerto</div>'
        f'<div style="color:#666">Responder sempre a letra mais comum daria '
        f'{100 * comum:.0f}%.</div>'
        f'<p><span style="background:#cce3fd">fundo azul</span> = acertou a letra &nbsp; '
        f'<span style="border-bottom:3px solid {LARANJA}">sublinhado laranja</span> = errou '
        f'(passe o mouse para ver a aposta dele)</p>'
        f'<div style="font-family:monospace;font-size:15px">{"".join(pedacos)}</div></div>'))


@torch.no_grad()
def atencao(modelo, vocabulario, frase):
    """Para onde o modelo olha na hora de escolher a letra que vem depois da frase."""
    frase = frase[-ms.CONTEXTO:]
    ms.prever_proxima(modelo, vocabulario, frase)
    pesos = modelo.blocos[-1].atencao.ultimos_pesos[0, :, -1].cpu().numpy()  # cabeças x letras
    figura, eixo = plt.subplots(figsize=(max(7, len(frase) * 0.42), 2.8))
    imagem = eixo.imshow(100 * pesos, cmap=AZUIS, vmin=0, aspect="auto")
    eixo.set_xticks(range(len(frase)), [c if c.strip() else "␣" for c in frase],
                    fontfamily="DejaVu Sans Mono", fontsize=13)
    eixo.set_yticks(range(ms.CABECAS), [f"cabeça {i + 1}" for i in range(ms.CABECAS)])
    eixo.tick_params(length=0, labelcolor=TINTA)
    eixo.spines[:].set_visible(False)
    eixo.set_title("Quanto mais escuro, mais ele olhou para aquela letra")
    figura.colorbar(imagem, ax=eixo, label="% da atenção", pad=0.02).outline.set_visible(False)
    _mostrar(figura)


def _limpar(texto, vocabulario):
    """Tira acentos e descarta o que não existe no vocabulário do modelo."""
    sem_acento = unicodedata.normalize("NFD", texto)
    return "".join(letra for letra in sem_acento if letra in vocabulario)


def responder(modelo, vocabulario, pergunta, personagem="ROMEO", temperatura=0.6):
    """Monta uma cena: alguém faz a pergunta e o modelo escreve a fala do personagem."""
    pergunta = _limpar(pergunta, vocabulario).strip()
    cena = f"First Citizen:\n{pergunta}\n\n{personagem}:\n"
    tudo = ms.escrever(modelo, vocabulario, cena, 300, temperatura, parar_em="\n\n")
    return tudo[len(cena):].strip()


def caixa_de_perguntas(modelo, vocabulario):
    import ipywidgets as w

    pergunta = w.Text(value="What is love?", description="Pergunta:",
                      layout=w.Layout(width="600px"))
    personagem = w.Dropdown(options=["ROMEO", "JULIET", "KING RICHARD III", "MENENIUS"],
                            description="Quem fala:")
    temperatura = w.FloatSlider(value=0.6, min=0.2, max=1.4, step=0.1, description="Ousadia:")
    botao = w.Button(description="Perguntar", button_style="primary")
    saida = w.Output()

    def ao_clicar(_):
        with saida:
            clear_output(wait=True)
            if not _limpar(pergunta.value, vocabulario).strip():
                print("Escreva uma pergunta primeiro.")
                return
            fala = responder(modelo, vocabulario, pergunta.value, personagem.value,
                             temperatura.value)
            display(HTML(f'<div style="{CAIXA}"><b>{personagem.value}</b>'
                         f'<div style="white-space:pre-wrap">{html.escape(fala)}</div></div>'))

    botao.on_click(ao_clicar)
    display(w.VBox([pergunta, personagem, temperatura, botao, saida]))
