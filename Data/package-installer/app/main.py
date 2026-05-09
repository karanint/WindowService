from fastapi import FastAPI
from app.api.routes import router as api_router

app = FastAPI(
    title="ATMS Backend API",
    version="1.0.0"
)

app.include_router(api_router, prefix="/api/v1/auth", tags=["OCR"])


@app.get("/")
def health_check():
    return {"status": "ANPR API running"}