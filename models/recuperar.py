import json

import joblib
import optuna
import pandas as pd

from carregar_dados import carregar
from experimento import PASTA_RUNS
from metricas import regression_metrics
from modelos import MODELOS

optuna.logging.set_verbosity(optuna.logging.WARNING)


def carregar_runs(dataset: str | None = None) -> pd.DataFrame:
    """Métricas de validação de cada run salva. Com `dataset`, carrega só as runs dele."""
    validacao, linhas = {}, []
    for pasta in sorted(PASTA_RUNS.iterdir()):
        if not (pasta / "config.json").exists():
            continue
        config = json.loads((pasta / "config.json").read_text())
        ds = config["dataset"]
        if dataset is not None and ds != dataset:
            continue
        if ds not in validacao:
            validacao[ds] = carregar(ds, "validacao")
        X, y, y_unidades = validacao[ds]
        metricas = regression_metrics(y_unidades, joblib.load(pasta / "modelo.joblib").predict(X), y)
        linhas.append({"modelo": config["modelo"], "dataset": ds, "run_id": pasta.name,
                       "params": config["params"], **metricas})
    
    return pd.DataFrame(linhas)


def recuperar(n_trials: int = 20, metrica: str = "wape"):
    runs = carregar_runs()
    menor_melhor = not metrica.startswith("r2")
    padroes, estudos = [], {}

    for (modelo, ds), grupo in runs.groupby(["modelo", "dataset"], sort=False):
        otimizado = callable(MODELOS[modelo].get("espaco"))
        trials = grupo.iloc[-n_trials:] if otimizado else grupo.iloc[0:0]
        padrao = grupo.iloc[:len(grupo) - len(trials)].iloc[-1]
        if padrao["params"] != MODELOS[modelo]["params"]:
            raise ValueError(f"{modelo}/{ds}: o run antes dos trials não tem os parâmetros padrão. "
                             f"Confira o n_trials ({n_trials}) e o conteúdo de models/runs/.")
        padroes.append(padrao.drop("params"))
        if otimizado:
            estudos[(modelo, ds)] = _remontar_estudo(modelo, trials, metrica, menor_melhor)

    return pd.DataFrame(padroes).reset_index(drop=True), estudos


def _remontar_estudo(modelo: str, trials: pd.DataFrame, metrica: str, menor_melhor: bool) -> optuna.Study:
    estudo = optuna.create_study(direction="minimize" if menor_melhor else "maximize")
    for params in trials["params"]:
        estudo.enqueue_trial(params)

    linhas = iter(trials.to_dict("records"))

    def objetivo(trial):
        MODELOS[modelo]["espaco"](trial)   # registra o espaço de busca
        linha = next(linhas)
        trial.set_user_attr("run_id", linha["run_id"])
        return linha[metrica]

    estudo.optimize(objetivo, n_trials=len(trials))
    return estudo
