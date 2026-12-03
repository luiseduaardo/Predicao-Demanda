# Predição de demanda

Este projeto responde ao desafio de previsão de demanda proposto pela Praso, uma plataforma de compras para restaurantes com entrega em até 24 horas. A ideia é estimar a demanda semanal de cada produto a partir do histórico de pedidos e do índice de preço.

## Escopo

- Análise exploratória dos pedidos e produtos, agregados por semana.
- Estimativa da elasticidade-preço da demanda por produto, curva e categoria.
- Modelo de previsão da demanda semanal de cada produto.
- Discussão sobre o uso do modelo em uma política de abastecimento.

## Dados

Os dados vêm em duas tabelas diárias:

- Produtos: identificador, curva, categoria, disponibilidade em estoque, índice de preço e data de coleta.
- Pedidos: identificador do produto, quantidade e data do pedido.

Os CSVs não são versionados. Coloque-os em `data/raw/`.

## Estrutura do repositório

```
.
├── data/
│   ├── raw/          # CSVs originais (não versionados)
│   └── processed/    # dados tratados
├── notebooks/        # análises e preparo dos dados
├── models/           # modelos e rastreamento de experimentos (ver models/README.md)
├── SPECIFICATIONS.md # enunciado do desafio
├── requirements.txt
└── LICENSE
```

## Como rodar

Crie um ambiente virtual, instale as dependências e abra os notebooks:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/
```

## Resultados

Os pedidos vão de 31/12/2025 a 01/04/2026. Depois de descartadas as semanas incompletas das pontas, o treino usa as semanas 2 a 9, a validação as semanas 10 e 11 e o teste as semanas 12 e 13. O cadastro limita bastante a análise: cerca de 74% das linhas do painel semanal são de produtos sem cadastro, e portanto sem curva, categoria ou índice de preço.

### Elasticidade-preço

A estimativa usa só as semanas de treino com índice de preço observado.

| Nível     | Grupos com estimativa | Observações por grupo (mediana) | R² médio |
| --------- | --------------------: | ------------------------------: | -------: |
| Produto   |                    68 |                               6 |    0,199 |
| Categoria |                    32 |                              12 |    0,146 |
| Curva     |                     2 |                             218 |    0,005 |

Nenhum nível mostrou uma relação forte entre índice de preço e demanda. Por curva, a elasticidade foi de -0,14 na A e -0,67 na B, com R² abaixo de 0,01 nas duas, então não há evidência de que o efeito seja diferente de zero. A curva foi o nível escolhido para o modelo por ter mais observações em cada grupo, garantindo uma melhor estabilidade.

### Previsão de demanda

Foram comparados uma regressão linear de uma variável (baseline), ElasticNet, Random Forest e HistGradientBoosting (HGB), com hiperparâmetros otimizados no Optuna. A métrica principal é o WAPE (erro absoluto total dividido pela demanda real total). O viés negativo indica previsão abaixo do real.

| Modelo        | WAPE validação | WAPE teste | Viés teste |
| ------------- | -------------: | ---------: | ---------: |
| HGB           |          45,8% |      57,7% |       -33% |
| Random Forest |          47,3% |      57,2% |       -37% |
| ElasticNet    |          48,3% |      57,5% |       -27% |
| Baseline      |          69,9% |      73,5% |       -59% |

O modelo final é o HGB, escolhido pela validação. No teste, seu WAPE é cerca de 21% menor que o do baseline, mas os três modelos otimizados ficaram praticamente empatados.

O erro se concentra nos produtos de maior volume. As linhas com demanda acima de 100 unidades somam 84% da demanda do teste e têm viés de -38%. Já entre 1 e 20 unidades, a previsão fica 18% acima do real.

### Explicabilidade

Pela análise com SHAP na validação, o histórico de demanda responde por 60% a 75% da importância nos três modelos. O índice de preço fica entre 11% e 14%, mas em 76% das linhas de validação o último valor usado era imputado, e parte desse peso parece vir de o preço estar ou não disponível. A elasticidade quase não influencia (no máximo 0,3%).

### Margem de segurança

Como os modelos tendem a subestimar a demanda, a reposição sugerida é a previsão multiplicada por um fator `k`, calibrado na validação supondo que uma unidade em falta custa o dobro de uma unidade em excesso. Excesso e falta são medidos em relação à demanda real total.

| Resultado no teste       | Linhas com demanda atendida | Excesso | Falta |
| ------------------------ | --------------------------: | ------: | ----: |
| Sem margem (k = 1)       |                         45% |     12% |   45% |
| Fator adotado (k = 1,40) |                         56% |     27% |   33% |

O custo 2 para 1 é uma suposição, já que os dados não trazem os custos de faltar ou sobrar produto. Em um uso real, o fator deve ser recalibrado com esses custos.

## Licença

MIT. Veja [LICENSE](LICENSE).
