"""HTTP endpoints; domain calculations remain in the service layer."""
from fastapi import APIRouter, Request, Query
from app.schemas.api import (HealthResponse, CropsResponse, LocationsResponse,
    YieldRequest, YieldResponse, RecommendationRequest, RecommendationResponse,
    AnalyticsResponse, PerformanceResponse)
from app.services.inference import SmartAgriService

router=APIRouter()

def service(req: Request) -> SmartAgriService:
    return req.app.state.smartagri

@router.get("/health",response_model=HealthResponse,tags=["system"])
def health(req: Request):
    srv=service(req)
    return {"status":"ok","service":"SmartAgri API","phase":6,
            "inference_ready":True,"models":list(srv.bundles.keys())}

@router.get("/api/crops",response_model=CropsResponse,tags=["metadata"])
def crops(req: Request):
    return service(req).crop_options()

@router.get("/api/locations",response_model=LocationsResponse,tags=["metadata"])
def locations(req: Request,crop: str|None=Query(None,max_length=100),state: str|None=Query(None,max_length=100)):
    return service(req).location_options(crop,state)

@router.post("/api/predict-yield",response_model=YieldResponse,tags=["prediction"])
def predict(req: Request,body: YieldRequest):
    return service(req).predict(body)

@router.post("/api/recommend-crop",response_model=RecommendationResponse,tags=["recommendation"])
def recommend(req: Request,body: RecommendationRequest):
    return service(req).recommend(body)

@router.get("/api/analytics",response_model=AnalyticsResponse,tags=["analytics"])
def analytics(req: Request,crop: str|None=Query(None,max_length=100),
              state: str|None=Query(None,max_length=100),season: str|None=Query(None,max_length=100)):
    return service(req).analytics(crop,state,season)

@router.get("/api/model-performance",response_model=PerformanceResponse,tags=["analytics"])
def performance(req: Request):
    return service(req).model_performance()
