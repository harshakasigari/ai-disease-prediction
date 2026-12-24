import json

from . import models
from .database import Base, SessionLocal, engine


def init():
    Base.metadata.create_all(bind=engine)


if __name__ == "__main__":
    init()
    print("Tables:", sorted(Base.metadata.tables))

    db = SessionLocal()

    old = db.query(models.User).filter_by(email="test@example.com").first()
    if old:
        db.delete(old)
        db.commit()

    user = models.User(name="Test User", email="test@example.com",
                       password_hash="not-a-real-hash")
    db.add(user)
    db.commit()
    db.refresh(user)

    db.add(models.Prediction(
        user_id=user.id, type="diabetes",
        input_data=json.dumps({"Glucose": 148}),
        result=json.dumps({"risk_percent": 83}),
        doctor_level="high",
    ))
    db.commit()

    print("After insert  -> users:", db.query(models.User).count(),
          "| predictions:", db.query(models.Prediction).count())

    db.delete(user)
    db.commit()

    print("After delete  -> users:", db.query(models.User).count(),
          "| predictions:", db.query(models.Prediction).count())
    db.close()