from fastapi import FastAPI

app = FastAPI(
    title="AI Disease Prediction and Solution System",
    description="Screening estimates and preliminary advice. Not a medical diagnosis.",
    version="0.1.0",
)


@app.get("/")
def home():
    return {"message": "AI Disease Prediction API is running"}


@app.get("/health")
def health():
    return {"status": "ok"}