"""Image appearance binary classifier with abstention, never food-safety grading."""
import base64, binascii, io, math, json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from .farm import CROPS

MAX_BYTES=5_000_000
MAX_PIXELS=12_000_000
LABELS=("normal_appearance","defect_suspected")

def decode(data):
    if not isinstance(data,bytes) or len(data)>MAX_BYTES: raise ValueError("이미지 크기는 5MB 이하입니다.")
    try:
        with Image.open(io.BytesIO(data)) as img:
            if img.format not in {"JPEG","PNG"} or img.width*img.height>MAX_PIXELS: raise ValueError("JPEG/PNG 및 1200만 픽셀 이하만 지원합니다.")
            if min(img.size)<64: raise ValueError("최소 64×64 이미지가 필요합니다.")
            img.verify()
        with Image.open(io.BytesIO(data)) as img:
            return ImageOps.exif_transpose(img).convert("RGB")
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as e:
        raise ValueError("이미지를 읽을 수 없습니다.") from e

def features(img):
    a=np.asarray(img.resize((96,96)),dtype=float)/255
    gray=a.mean(axis=2)
    if gray.mean()<.04 or gray.mean()>.96 or gray.std()<.018:
        raise ValueError("너무 어둡거나 밝거나 특징이 부족한 사진입니다.")
    hsv=np.asarray(img.resize((96,96)).convert("HSV"),dtype=float)/255
    hist=[]
    for channel in [*a.transpose(2,0,1),*hsv.transpose(2,0,1)]:
        hist.extend(np.histogram(channel,bins=12,range=(0,1))[0]/channel.size)
        hist.extend([channel.mean(),channel.std()])
    for part in [gray[:48,:48],gray[:48,48:],gray[48:,:48],gray[48:,48:]]:
        hist.extend([part.mean(),part.std(),np.abs(np.diff(part,axis=0)).mean(),np.abs(np.diff(part,axis=1)).mean()])
    return np.array(hist)

def fingerprint(img):
    g=np.asarray(img.convert("L").resize((9,8)))
    return ''.join('1' if x else '0' for x in (g[:,1:]>g[:,:-1]).flatten())

def classify(crop,data,model_dir=None):
    if crop not in CROPS: raise ValueError("지원하지 않는 작물입니다.")
    x=features(decode(data))
    directory=Path(model_dir) if model_dir else Path(__file__).with_name("models")
    path=directory/(crop+".json")
    review={"crop":crop,"label":"review","score":None,"warning":"외관 판독 보조이며 식품 안전 또는 공식 등급을 판단하지 않습니다."}
    if not path.is_file(): return {**review,"reason":"qualified_model_unavailable"}
    model=json.loads(path.read_text())
    if model.get("crop")!=crop or model.get("qualified") is not True or model.get("source_kind")!="real_labeled_images":
        return {**review,"reason":"qualified_model_unavailable"}
    z=float(np.dot((x-np.array(model["mean"]))/np.array(model["scale"]),np.array(model["coef"]))+model["intercept"])
    p=1/(1+math.exp(-max(-50,min(50,z))))
    score=max(p,1-p)
    if score<model["threshold"]: return {**review,"reason":"low_confidence","score":round(score,4)}
    return {**review,"label":LABELS[int(p>=.5)],"score":round(score,4),"reason":"model_assisted_appearance"}

def from_base64(value):
    if not isinstance(value,str) or len(value)>((MAX_BYTES+2)//3)*4: raise ValueError("이미지 크기는 5MB 이하입니다.")
    try: return base64.b64decode(value,validate=True)
    except (ValueError,binascii.Error) as e: raise ValueError("유효하지 않은 Base64 이미지입니다.") from e
