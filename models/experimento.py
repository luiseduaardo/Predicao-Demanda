import argparse
import json
from datetime import datetime
from pathlib import Path

import joblib
import wandb

from carregar_dados import DATASETS, DATASETS_INFO, carregar
from metricas import regression_metrics
from modelos import MODELOS

PROJETO_WANDB = "predicao-demanda"
MODO_WANDB = "online"
PASTA_RUNS = Path(__file__).resolve().parent / "runs"


def rodar(modelo: str, params: dict | None = None, dataset: str = "imputado_curva", grupo: str | None = None,
          verbose: bool = True) -> dict:
    """Treina e registra uma run. Devolve {"run_id", "wandb_id", "validacao"}."""
    if modelo not in MODELOS:
        raise ValueError(f"Modelo '{modelo}' não encontrado")

    params = {**MODELOS[modelo].get("params", {}), **(params or {})}
    run_id = f"{modelo}_{dataset}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    pasta = PASTA_RUNS / run_id
    pasta.mkdir(parents=True, exist_ok=True)

    # base e nível da elasticidade viram campos próprios, para agrupar e filtrar no W&B
    base, elasticidade = DATASETS_INFO[dataset]
    config = {"modelo": modelo, "dataset": dataset, "base": base, "elasticidade": elasticidade, "params": params}

    # tira as mensagens do W&B
    settings = wandb.Settings(silent=True, x_disable_stats=True, x_disable_meta=True)
    run = wandb.init(project=PROJETO_WANDB, name=run_id, group=grupo, tags=[dataset, base, f"elasticidade_{elasticidade}", modelo],
                     mode=MODO_WANDB, dir=str(PASTA_RUNS), config=config, settings=settings)

    try:
        X, y, y_unidades = carregar(dataset, "treino")
        X_val, y_val, y_val_unidades = carregar(dataset, "validacao")

        estimador = MODELOS[modelo]["criar"](params)
        estimador.fit(X, y)

        treino = regression_metrics(y_unidades, estimador.predict(X), y)
        validacao = regression_metrics(y_val_unidades, estimador.predict(X_val), y_val)

        run.log({**{f"treino/{k}": v for k, v in treino.items()},
                 **{f"validacao/{k}": v for k, v in validacao.items()}})

        joblib.dump(estimador, pasta / "modelo.joblib")
        (pasta / "config.json").write_text(json.dumps(config, indent=2))
        if verbose:
            print(f"[{run_id}] validação: " + "  ".join(f"{k}={v:.4f}" for k, v in validacao.items()))
        wandb_id = run.id
    finally:
        run.finish()

    return {"run_id": run_id, "wandb_id": wandb_id, "validacao": validacao}


def marcar_melhor(wandb_id: str, tag: str = "best") -> None:
    """Adiciona a tag `best` na run do W&B (só no modo online)."""
    if MODO_WANDB != "online":
        return
    api = wandb.Api()
    run = api.run(f"{api.default_entity}/{PROJETO_WANDB}/{wandb_id}")
    if tag not in run.tags:
        run.tags = [*run.tags, tag]
        run.update()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("modelo")
    p.add_argument("--dataset", default="imputado_curva", choices=DATASETS)
    a = p.parse_args()

    rodar(a.modelo, dataset=a.dataset)
