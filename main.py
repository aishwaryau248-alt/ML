from fastapi import FastAPI
import joblib
from app.services.predictor import Predictor
from app.logger import logger
from app.models.schemas import IrisRequest,PredictionResult,BatchRequest
from contextlib import asynccontextmanager
from typing import List
@asynccontextmanager
async def lifespan(app: FastAPI):
    model = joblib.load("iris_model.pkl") 
    predictor = Predictor(model)
    app.state.predictor = predictor
    logger.info("Model loaded and predictor initialized.")
    try:
         yield
    finally:
        logger.info("Shutting down the application.")
app = FastAPI(lifespan=lifespan)
@app.get("/root") 
async def root():
    return {"message": "Welcome to the Iris Prediction API"}
@app.get("/health")
async def health_check():
    model_loaded = hasattr(app.state, "predictor")
    return {"status": "healthy" if model_loaded else "unhealthy"}  
@app.post("/predict", response_model=PredictionResult)
async def predict(data: IrisRequest):
    predictor: Predictor = app.state.predictor
    logger.info("Single prediction endpoint request:%s", data.model_dump())
    result = predictor.predict(data)
    logger.info("Single prediction endpoint response:%s", result)
    return result 

@app.post("/batch_predict", response_model=List[PredictionResult])
async def batch_predict(batch_data: BatchRequest):
    predictor: Predictor = app.state.predictor
    logger.info("Batch prediction endpoint request:%s", batch_data.model_dump())
    results = []
    for flower in batch_data.flowers:
        result = predictor.predict(flower)
        results.append(result)
    logger.info("Batch prediction endpoint response: %s", results)
    return results


