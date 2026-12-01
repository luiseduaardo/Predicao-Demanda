from pathlib import Path

import pandas as pd

PASTA_DADOS = Path(__file__).resolve().parents[1] / "data" / "processed"

# dataset -> (base, nível da elasticidade usada como variável explicativa)
DATASETS_INFO = {
    "imputado_curva": ("imputado", "curva"),
    "imputado_categoria": ("imputado", "categoria"),
    "sem_faltantes": ("sem_faltantes", "curva"),
}
DATASETS = tuple(DATASETS_INFO)
ALVO = "qtd_total_log"         # o que o modelo prevê (log1p da demanda semanal)
ALVO_UNIDADES = "qtd_total"     # a mesma demanda, em unidades (usada nas métricas)
IDS = ["id_produto", "no_semana", "semana"]   # não entram como variável explicativa


def carregar(dataset: str, fase: str):
    """
    in: dataset: um dos DATASETS. fase: 'treino', 'validacao' ou 'teste'.
    out: Devolve X (variáveis), y (alvo em log) e y_unidades (alvo em unidades).
    """

    if dataset not in DATASETS:
        raise ValueError(f"Dataset inválido: {dataset!r}.")

    df = pd.read_csv(PASTA_DADOS / dataset / f"{fase}.csv")
    X = df.drop(columns=IDS + [ALVO, ALVO_UNIDADES])
    
    return X, df[ALVO], df[ALVO_UNIDADES]
