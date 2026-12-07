from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from pypmml import Model


BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
MODEL_PATH = BASE_DIR / "models" / "modelo_classificacao_vinho.pmml"

# Ordem e nomes dos atributos usados no treinamento (notebook, seção 6)
ATRIBUTOS = [
    "acidez_fixa", "acidez_volatil", "acido_citrico", "acucar_residual",
    "cloretos", "so2_livre", "so2_total", "densidade", "ph",
    "sulfatos", "alcool",
]

app = FastAPI(title="API de Classificação de Vinho (tinto × branco)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = Model.load(str(MODEL_PATH))

app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


class VinhoFeatures(BaseModel):
    acidez_fixa: float = Field(ge=0)
    acidez_volatil: float = Field(ge=0)
    acido_citrico: float = Field(ge=0)
    acucar_residual: float = Field(ge=0)
    cloretos: float = Field(ge=0)
    so2_livre: float = Field(ge=0)
    so2_total: float = Field(ge=0)
    densidade: float = Field(gt=0)
    ph: float = Field(ge=0, le=14)
    sulfatos: float = Field(ge=0)
    alcool: float = Field(ge=0, le=100)


@app.get("/")
def frontend():
    return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.get("/health")
def health():
    return {"status": "running"}


@app.post("/predict")
def predict(features: VinhoFeatures):
    try:
        input_dict = features.model_dump()
        input_df = pd.DataFrame([input_dict])[ATRIBUTOS]

        result = model.predict(input_df)

        if hasattr(result, "toPandas"):
            result_df = result.toPandas()
        else:
            result_df = pd.DataFrame(result)

        result_dict = result_df.iloc[0].to_dict()

        prediction_column = None

        for column_name in result_dict.keys():
            if str(column_name).lower().startswith("predicted_"):
                prediction_column = column_name
                break

        if prediction_column is None:
            for column_name, value in result_dict.items():
                if str(value).lower() in ("tinto", "branco"):
                    prediction_column = column_name
                    break

        if prediction_column is None:
            raise ValueError(f"Classe prevista não encontrada no retorno do modelo: {result_dict}")

        classe = str(result_dict[prediction_column]).lower()

        return {
            "tipo_previsto": classe,
            "prediction_column": str(prediction_column),
            "raw_result": {str(k): v for k, v in result_dict.items()},
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Erro ao executar predição PMML: {str(exc)}"
        )
