from fastapi import FastAPI, HTTPException

from app.schemas import (
    FieldInput,
    MultipleFields,
    PredictionResponse,
    RankingResponse
)

from app.prediction import (
    rf_model,
    feature_columns,
    class_labels,
    prepare_input,
    predict_stress
)

from app.ranking import create_ranking


app = FastAPI(
    title="Crop Stress and Irrigation Priority API",
    description="Predict crop stress and rank fields for irrigation.",
    version="1.0"
)
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():

    return {
        "message": "Crop Stress Prediction API is running"
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": rf_model is not None
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_field(field: FieldInput):

    try:

        field_data = field.model_dump()

        X, location_ids = prepare_input([field_data])

        predictions, probabilities = predict_stress(X)

        result = create_ranking(
            [field_data],
            predictions,
            probabilities,
            rf_model.classes_
        )

        return result[0]

    except ValueError as e:

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )


@app.post("/rank-fields", response_model=RankingResponse)
def rank_fields(data: MultipleFields):

    if len(data.fields) == 0:
        raise HTTPException(
            status_code=400,
            detail="Please provide at least one field"
        )

    try:

        fields = [
            field.model_dump()
            for field in data.fields
        ]

        X, location_ids = prepare_input(fields)

        predictions, probabilities = predict_stress(X)

        results = create_ranking(
            fields,
            predictions,
            probabilities,
            rf_model.classes_
        )

        return {
            "fields": results
        }

    except ValueError as e:

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )