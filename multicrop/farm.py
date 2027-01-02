"""Farm-level, chronological calibration; no cross-farm pooling."""
import math
from statistics import median, mean
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CROPS = {"apple":"사과","pear":"배","grape":"포도","onion":"양파"}
FEATURES = ("temperature_c", "rain_mm", "sunshine_hours")
BOUNDS = ((-30,50),(0,10000),(0,8760))

def number(value, low, high):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError("수치 입력 범위를 확인하세요.")
    return float(value)

def season(row):
    if not isinstance(row,dict) or set(row) - {"year","area_m2","harvest_kg",*FEATURES}:
        raise ValueError("농가 기록 필드가 잘못되었습니다.")
    year = number(row.get("year"),1900,2200)
    if not year.is_integer(): raise ValueError("연도는 정수여야 합니다.")
    area = number(row.get("area_m2"),1,10_000_000)
    kg = number(row.get("harvest_kg"),0,100_000_000)
    rate = number(kg/area*1000,0,100_000)
    supplied = [k in row for k in FEATURES]
    if any(supplied) and not all(supplied): raise ValueError("기상 변수는 모두 입력하거나 모두 생략하세요.")
    x = [number(row[k],*bound) for k,bound in zip(FEATURES,BOUNDS)] if all(supplied) else None
    return int(year),rate,x

def predict(rows,x,method):
    if method == "ridge":
        model = make_pipeline(StandardScaler(),Ridge(alpha=10))
        model.fit([r[2] for r in rows],[r[1] for r in rows])
        return max(0,float(model.predict([x])[0]))
    return median(r[1] for r in rows[-3:])

def farm_estimate(crop, history, target_year, area_m2, weather=None):
    if crop not in CROPS: raise ValueError("지원하지 않는 작물입니다.")
    area = number(area_m2,1,10_000_000)
    year = number(target_year,1900,2200)
    if not year.is_integer(): raise ValueError("연도는 정수여야 합니다.")
    if not isinstance(history,list) or len(history)>60: raise ValueError("기록은 최대 60개입니다.")
    rows = sorted((season(r) for r in history),key=lambda r:r[0])
    years = [r[0] for r in rows]
    if len(set(years))!=len(years) or any(y>=year for y in years): raise ValueError("중복 또는 목표연도 이후 기록은 사용할 수 없습니다.")
    if weather is not None and (not isinstance(weather,dict) or set(weather)!=set(FEATURES)):
        raise ValueError("목표 기상 변수 3개를 입력하세요.")
    x = [number(weather[k],*b) for k,b in zip(FEATURES,BOUNDS)] if weather is not None else None
    if len(rows)<5:
        return {"crop":crop,"status":"insufficient_history","history_count":len(rows),"estimated_kg":None,"warning":"최소 5개 완료 재배연도 기록이 필요합니다."}
    weather_ready = len(rows)>=10 and x is not None and all(r[2] is not None for r in rows)
    errors = {"median":[],"ridge":[]}
    selected_errors=[]
    for i in range(3,len(rows)):
        past, actual, current_x = rows[:i],rows[i][1],rows[i][2]
        base=abs(predict(past,None,"median")-actual)
        selection = "ridge" if len(errors["ridge"])>=3 and mean(errors["ridge"])<mean(errors["median"][-len(errors["ridge"]):]) else "median"
        if weather_ready and i>=6:
            ridge=abs(predict(past,current_x,"ridge")-actual)
            errors["ridge"].append(ridge)
            selected_errors.append(ridge if selection=="ridge" else base)
        else: selected_errors.append(base)
        errors["median"].append(base)
    use_ridge=weather_ready and len(errors["ridge"])>=3 and mean(errors["ridge"])<mean(errors["median"][-len(errors["ridge"]):])
    method="ridge" if use_ridge else "median"
    rate=predict(rows,x,method)
    residual=max(selected_errors)
    return {"crop":crop,"status":"farm_history_estimate","history_count":len(rows),"method":method,
            "estimated_kg":round(rate*area/1000,2),"historical_error_envelope_kg":[round(max(0,rate-residual)*area/1000,2),round((rate+residual)*area/1000,2)],
            "walk_forward_cases":len(selected_errors),"walk_forward_mae_kg_10a":round(mean(selected_errors),2),
            "baseline_mae_kg_10a":round(mean(errors["median"]),2),
            "weather_candidate_mae_kg_10a":round(mean(errors["ridge"]),2) if errors["ridge"] else None,
            "warning":"한 농가·한 품종·동일 생육 관측기간의 완료 기록만 입력하세요. 과거 오차 범위이며 수확 보장 또는 통계적 신뢰구간이 아닙니다."}
