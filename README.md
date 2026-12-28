# My Mini GPT

Uma pequena IA de texto, treinada do zero com textos de Machado de Assis, para entender como os modelos de linguagem funcionam.

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NicoliniCode/My-Mini-GPT/blob/main/mini_gpt_colab.ipynb)

Clique no botão acima, escolha uma GPU em *Ambiente de execução → Alterar o tipo de ambiente de execução* e rode os blocos de cima para baixo. O notebook mostra:

1. a base de texto e como ela vira números (tokenização);
2. o modelo antes de aprender, apostando ao acaso;
3. o treino ao vivo, com o erro caindo e o texto melhorando;
4. uma prova com um trecho que o modelo nunca viu;
5. para onde ele "olha" ao escolher cada letra (atenção);
6. uma caixa para fazer perguntas ao modelo treinado.

O modelo imita o estilo de Machado de Assis, mas não entende perguntas: ele só aprendeu a continuar textos.

## Arquivos

| Arquivo | O que é |
|---|---|
| `mini_gpt_colab.ipynb` | O notebook, com explicações e gráficos |
| `mini_gpt.py` | O modelo e o treino, comentados em português |
| `graficos.py` | Os desenhos usados no notebook |
| `dados/machado.txt` | O texto de treino |
| [`exemplos/do-pedido-ao-codigo/`](exemplos/do-pedido-ao-codigo) | Página interativa: como um pedido vira tokens, passa pelos pesos e volta como código. [Abrir no navegador](https://nicolinicode.github.io/My-Mini-GPT/exemplos/do-pedido-ao-codigo/) |

## Rodar sem o Colab

```
pip install torch
python mini_gpt.py treinar
python mini_gpt.py gerar --inicio "Capitu "
```

## Sobre o texto

São três romances de Machado de Assis (1839-1908), em domínio público: *Memórias Póstumas de Brás Cubas*, *Quincas Borba* e *Dom Casmurro*. A transcrição digital é a da [Obra Completa publicada pelo MEC](http://machado.mec.gov.br/), obtida pelo [NLTK](https://github.com/nltk/nltk_data), que a distribui como domínio público. Para o treino, foram retirados os prólogos, os títulos dos capítulos e os poucos parágrafos com símbolos raros.
