import io
import json
import logging
import uuid
from pathlib import Path
from typing import Literal, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ml.advisor import advise
from ml.tabular.predictor import predict as predict_tabular

from ..database import get_db
from ..deps import get_current_user
from ..models import AuditLog, Prediction, Scan, User

router = APIRouter(prefix="/predict", tags=["Predictions"])
log = logging.getLogger("uvicorn.error")

UPLOAD_DIR = Path("uploads")
ALLOWED_EXT = {".jpg", ".jpeg", ".png"}
MAX_BYTES = 10 * 1024 * 1024


class DiabetesIn(BaseModel):
    Pregnancies: Optional[int] = Field(default=None, ge=0, le=25)
    Glucose: float = Field(ge=40, le=500, description="Blood glucose in mg/dL")
    BloodPressure: Optional[float] = Field(default=None, ge=30, le=250,
                                           description="Diastolic blood pressure in mm Hg")
    SkinThickness: Optional[float] = Field(default=None, ge=1, le=100,
                                           description="Skin fold thickness in mm")
    Insulin: Optional[float] = Field(default=None, ge=1, le=900,
                                     description="2-hour insulin in mu U/ml")
    BMI: float = Field(ge=10, le=80)
    DiabetesPedigreeFunction: Optional[float] = Field(default=None, ge=0, le=3,
                                                      description="Family history score")
    Age: int = Field(ge=1, le=120)
    danger_sign_present: bool = Field(default=False, description="Tick if you have a danger sign")


class HeartIn(BaseModel):
    age: int = Field(ge=1, le=120)
    sex: Literal[0, 1] = Field(description="0 = female, 1 = male")
    cp: Literal[1, 2, 3, 4] = Field(
        description="Chest pain: 1 typical angina, 2 atypical angina, 3 non-anginal, 4 no symptoms")
    trestbps: Optional[float] = Field(default=None, ge=60, le=300,
                                      description="Resting blood pressure in mm Hg")
    chol: Optional[float] = Field(default=None, ge=80, le=700, description="Cholesterol in mg/dL")
    fbs: Optional[Literal[0, 1]] = Field(default=None,
                                         description="Fasting sugar above 120 mg/dL: 1 yes, 0 no")
    restecg: Optional[Literal[0, 1, 2]] = Field(
        default=None, description="ECG: 0 normal, 1 ST-T abnormality, 2 left ventricular thickening")
    thalach: Optional[float] = Field(default=None, ge=50, le=250, description="Maximum heart rate")
    exang: Optional[Literal[0, 1]] = Field(default=None,
                                           description="Chest pain on exercise: 1 yes, 0 no")
    oldpeak: Optional[float] = Field(default=None, ge=0, le=10, description="ST depression on ECG")
    slope: Optional[Literal[1, 2, 3]] = Field(default=None,
                                              description="ST slope: 1 up, 2 flat, 3 down")
    ca: Optional[Literal[0, 1, 2, 3]] = Field(default=None, description="Major vessels seen (0 to 3)")
    thal: Optional[Literal[3, 6, 7]] = Field(
        default=None, description="Thalassemia test: 3 normal, 6 fixed defect, 7 reversible defect")
    danger_sign_present: bool = Field(default=False, description="Tick if you have a danger sign")


def _save_upload(file: UploadFile, user_id: int) -> Path:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(400, "Please upload a JPG or PNG image")
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image is too large (10 MB at most)")
    try:
        Image.open(io.BytesIO(data)).verify()
    except Exception:
        raise HTTPException(400, "This file is not a valid image")
    folder = UPLOAD_DIR / str(user_id)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{uuid.uuid4().hex}{ext}"
    path.write_bytes(data)
    return path


def _store(db: Session, user: User, ptype: str, inputs: dict, advice: dict,
           scan_path: Optional[Path] = None) -> Prediction:
    row = Prediction(
        user_id=user.id,
        type=ptype,
        input_data=json.dumps(inputs),
        result=json.dumps(advice),
        doctor_level=advice["doctor_level"],
    )
    db.add(row)
    db.flush()
    if scan_path:
        db.add(Scan(prediction_id=row.id, file_path=str(scan_path), scan_type=ptype))
    db.add(AuditLog(user_id=user.id, action=f"predict {ptype}"))
    db.commit()
    db.refresh(row)
    return row


@router.post("/diabetes")
def diabetes(data: DiabetesIn, user: User = Depends(get_current_user),
             db: Session = Depends(get_db)):
    values = data.model_dump(exclude={"danger_sign_present"})
    advice = advise(predict_tabular("diabetes", values), data.danger_sign_present)
    row = _store(db, user, "diabetes", values, advice)
    return {"prediction_id": row.id, "advice": advice}


@router.post("/heart")
def heart(data: HeartIn, user: User = Depends(get_current_user),
          db: Session = Depends(get_db)):
    values = data.model_dump(exclude={"danger_sign_present"})
    advice = advise(predict_tabular("heart", values), data.danger_sign_present)
    row = _store(db, user, "heart", values, advice)
    return {"prediction_id": row.id, "advice": advice}


@router.post("/chest-xray")
def chest_xray(file: UploadFile = File(...), danger_sign_present: bool = Form(False),
               user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    path = _save_upload(file, user.id)
    try:
        from ml.imaging.image_predictor import predict_chest
        result = predict_chest(str(path))
    except Exception:
        log.exception("Chest X-ray analysis failed")
        path.unlink(missing_ok=True)
        raise HTTPException(500, "Could not analyse this image")
    advice = advise(result, danger_sign_present)
    row = _store(db, user, "chest_xray", {"file": path.name}, advice, path)
    return {"prediction_id": row.id, "advice": advice}


@router.post("/brain-mri")
def brain_mri(file: UploadFile = File(...), danger_sign_present: bool = Form(False),
              user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    path = _save_upload(file, user.id)
    try:
        from ml.imaging.image_predictor import predict_brain
        result = predict_brain(str(path))
    except Exception:
        log.exception("Brain MRI analysis failed")
        path.unlink(missing_ok=True)
        raise HTTPException(500, "Could not analyse this image")
    advice = advise(result, danger_sign_present)
    row = _store(db, user, "brain_mri", {"file": path.name}, advice, path)
    return {"prediction_id": row.id, "advice": advice}