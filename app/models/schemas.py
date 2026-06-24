from pydantic import BaseModel, Field
from typing import List

class IrisRequest(BaseModel):
    sepal_length: float = Field(..., gt=0)
    sepal_width: float = Field(..., gt=0)
    petal_length: float = Field(..., gt=0)
    petal_width: float = Field(..., gt=0)
    
class BatchRequest(BaseModel):
    flowers: List[IrisRequest]


class PredictionResult(BaseModel):
    species: str
    confidence: float
    