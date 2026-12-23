"""SmartAgri FastAPI application entry point."""
from contextlib import asynccontextmanager
import logging
import os

# Bound CPU threads before TensorFlow is first imported by model loading.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS","2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS","2")

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from app.core.config import MODEL_DIR, RAW_DIR, CORS_ORIGINS
from app.routes.api import router
from app.services.inference import SmartAgriService, UserInputError

logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log=logging.getLogger("smartagri")

@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Loading trained SmartAgri models and data")
    try:
        app.state.smartagri=SmartAgriService(MODEL_DIR,RAW_DIR)
    except Exception:
        log.exception("Startup failed. Run 02_preprocess.py and 03_train_models.py, and check raw data paths.")
        raise
    log.info("SmartAgri inference is ready")
    yield
    log.info("SmartAgri API shutdown")

app=FastAPI(
    title="SmartAgri Portal API",version="0.6.0",
    description="Actual trained crop yield and crop recommendation models, historical data and measured evaluation metrics.",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware,allow_origins=CORS_ORIGINS,allow_credentials=False,
    allow_methods=["GET","POST"],allow_headers=["Content-Type"])

@app.exception_handler(UserInputError)
async def invalid_input(request: Request,exc: UserInputError):
    return JSONResponse(status_code=422,content={"detail":str(exc)})

@app.exception_handler(Exception)
async def unexpected_error(request: Request,exc: Exception):
    log.exception("Unexpected API failure on %s",request.url.path)
    return JSONResponse(status_code=500,content={"detail":"An internal error occurred. Check the backend logs."})

app.include_router(router)
