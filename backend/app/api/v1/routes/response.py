from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.inference_security import require_inference_key
from app.db.session import get_db
from app.schemas.response import DecisionRequest, NoteCreate
from app.services.response import ResponseConflict, ResponseNotFound, ResponseService

router = APIRouter(prefix="/response", dependencies=[Depends(require_inference_key)])
service = ResponseService()


@router.get("/incidents")
def incidents(db: Session = Depends(get_db)):
    return service.list_incidents(db)


@router.get("/incidents/{incident_id}")
def incident_detail(incident_id: int, db: Session = Depends(get_db)):
    try:
        return service.detail(db, incident_id)
    except ResponseNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/incidents/{incident_id}/notes")
def add_note(incident_id: int, payload: NoteCreate, db: Session = Depends(get_db)):
    try:
        service.note(db, incident_id, payload.author, payload.body)
        return {"status": "recorded"}
    except ResponseNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/incidents/{incident_id}/recommendations/{recommendation_id}/approve")
def approve(incident_id: int, recommendation_id: int, payload: DecisionRequest, db: Session = Depends(get_db)):
    try:
        return service.decide(db, incident_id, recommendation_id, payload.actor, True, payload.reason)
    except ResponseNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ResponseConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/incidents/{incident_id}/recommendations/{recommendation_id}/reject")
def reject(incident_id: int, recommendation_id: int, payload: DecisionRequest, db: Session = Depends(get_db)):
    try:
        return service.decide(db, incident_id, recommendation_id, payload.actor, False, payload.reason)
    except ResponseNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ResponseConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/incidents/{incident_id}/recommendations/{recommendation_id}/execute")
def execute(incident_id: int, recommendation_id: int, payload: DecisionRequest, db: Session = Depends(get_db)):
    try:
        return service.execute(db, incident_id, recommendation_id, payload.actor)
    except ResponseNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ResponseConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/incidents/{incident_id}/close")
def close(incident_id: int, payload: DecisionRequest, db: Session = Depends(get_db)):
    try:
        service.close(db, incident_id, payload.actor, payload.reason)
        return {"status": "closed"}
    except ResponseNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ResponseConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
