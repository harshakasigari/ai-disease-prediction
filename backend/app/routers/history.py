import json
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..database import get_db
from ..deps import get_current_user
from ..models import Prediction, User

router = APIRouter(prefix="/history", tags=["History"])


def _own(db: Session, user: User, prediction_id: int) -> Prediction:
    row = db.get(Prediction, prediction_id)
    if row is None or row.user_id != user.id:
        raise HTTPException(404, "Not found")
    return row


@router.get("")
def list_history(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = (db.query(Prediction).filter_by(user_id=user.id)
            .order_by(Prediction.id.desc()).all())
    return [
        {
            "id": r.id,
            "type": r.type,
            "finding": json.loads(r.result).get("finding"),
            "doctor_level": r.doctor_level,
            "created_at": r.created_at,
        }
        for r in rows
    ]


@router.get("/{prediction_id}")
def get_one(prediction_id: int, user: User = Depends(get_current_user),
            db: Session = Depends(get_db)):
    row = _own(db, user, prediction_id)
    return {
        "id": row.id,
        "type": row.type,
        "created_at": row.created_at,
        "inputs": json.loads(row.input_data),
        "advice": json.loads(row.result),
    }


@router.delete("/{prediction_id}")
def delete_one(prediction_id: int, user: User = Depends(get_current_user),
               db: Session = Depends(get_db)):
    row = _own(db, user, prediction_id)
    for scan in row.scans:
        Path(scan.file_path).unlink(missing_ok=True)
    db.delete(row)
    db.commit()
    return {"message": "Deleted"}