# My Mini GPT

Uma pequena IA de texto, treinada do zero com Shakespeare, para entender como os modelos de linguagem funcionam.

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NicoliniCode/My-Mini-GPT/blob/main/mini_gpt_colab.ipynb)

Clique no botão acima, escolha uma GPU em *Ambiente de execução → Alterar o tipo de ambiente de execução* e rode os blocos de cima para baixo. O notebook mostra:

1. a base de texto e como ela vira números (tokenização);
2. o modelo antes de aprender, apostando ao acaso;
3. o treino ao vivo, com o erro caindo e o texto melhorando;
4. uma prova com um trecho que o modelo nunca viu;
5. para onde ele "olha" ao escolher cada letra (atenção);
6. uma caixa para fazer perguntas ao modelo treinado.

O modelo imita o estilo de Shakespeare, mas não entende perguntas: ele só aprendeu a continuar textos.

## Arquivos

| Arquivo | O que é |
|---|---|
| `mini_gpt_colab.ipynb` | O notebook, com explicações e gráficos |
| `mini_shakespeare.py` | O modelo e o treino, comentados em português |
| `graficos.py` | Os desenhos usados no notebook |
| `dados/shakespeare.txt` | O texto de treino (conjunto [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare), de Andrej Karpathy) |
| [`exemplos/do-pedido-ao-codigo/`](exemplos/do-pedido-ao-codigo) | Página interativa: como um pedido vira tokens, passa pelos pesos e volta como código |

## Rodar sem o Colab

```
pip install torch
python mini_shakespeare.py treinar
python mini_shakespeare.py gerar --inicio "ROMEO:"
```
