from fastapi import FastAPI

from . import models  # noqa: F401  (registers the tables)
from .database import Base, engine
from .routers import auth

Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="AI Disease Prediction and Solution System",
    description="Screening estimates and preliminary advice. Not a medical diagnosis.",
    version="0.2.0",
)

app.include_router(auth.router)


@app.get("/")
def home():
    return {"message": "AI Disease Prediction API is running"}


@app.get("/health")
def health():
    return {"status": "ok"}