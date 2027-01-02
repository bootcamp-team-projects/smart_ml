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

from .farm import farm_estimate
from .quality import classify, from_base64
from pydantic import StrictInt, Field

class FarmInput(BaseModel):
    model_config=ConfigDict(extra="forbid")
    crop: str
    history: list[dict] = Field(max_length=60)
    target_year: StrictInt
    area_m2: StrictFloat
    weather: dict | None = None

class QualityInput(BaseModel):
    model_config=ConfigDict(extra="forbid")
    crop: str
    image_base64: str = Field(max_length=6_666_668)

@app.post("/api/v1/owner/ml/farm-estimates")
def farm(request: FarmInput):
    try: return {"data":farm_estimate(**request.model_dump())}
    except ValueError as e: raise HTTPException(422,detail=str(e)) from e

@app.post("/api/v1/owner/ml/image-quality")
def quality(request: QualityInput):
    try: return {"data":classify(request.crop,from_base64(request.image_base64))}
    except ValueError as e: raise HTTPException(422,detail=str(e)) from e

@app.get("/advanced",include_in_schema=False)
def advanced():
    return FileResponse(Path(__file__).with_name("advanced.html"))
