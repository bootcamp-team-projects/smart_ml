from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, StrictFloat
from .forecast import estimate

app = FastAPI(title="Harvest Slot · 작물별 참고 수확량",version="0.1.0")
class CropInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    crop: str
    area_m2: StrictFloat

@app.get("/", include_in_schema=False)
def demo():
    return FileResponse(Path(__file__).with_name("preview.html"))

@app.post("/api/v1/owner/ml/crop-estimates")
def crop_estimate(request: CropInput):
    try:
        return {"data":estimate(request.crop, request.area_m2),"message":"success","error":None}
    except ValueError as exc:
        raise HTTPException(status_code=422,detail=str(exc)) from exc
