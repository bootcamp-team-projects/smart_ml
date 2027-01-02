"""National yield reference estimates; not farm-calibrated predictions."""
import csv
import math
from pathlib import Path
from statistics import mean

CROPS = {"apple": "사과", "pear": "배", "grape": "포도", "onion": "양파"}
DATA = Path(__file__).with_name("data.csv")
SOURCES = {
    "apple": "https://nihhs.go.kr/farmer/statistics/statistics.do?t_cd=0203",
    "pear": "https://nihhs.go.kr/farmer/statistics/statistics.do?t_cd=0203",
    "grape": "https://nihhs.go.kr/farmer/statistics/statistics.do?t_cd=0203",
    "onion": "https://nihhs.go.kr/farmer/statistics/statistics.do?t_cd=0202",
}

def load_data():
    data = {key: [] for key in CROPS}
    with DATA.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            crop = row["crop"]
            area, mass = float(row["area_thousand_ha"]), float(row["production_thousand_t"])
            if not (math.isfinite(area) and math.isfinite(mass) and area > 0 and mass > 0):
                raise ValueError("invalid reference data")
            # thousand tonnes / thousand hectares = tonnes per hectare;
            # 1 tonne/hectare = 100 kg per 10a.
            data[crop].append((int(row["year"]), mass / area * 100))
    for rows in data.values():
        if [year for year, _ in rows] != list(range(2015, 2025)):
            raise ValueError("incomplete or duplicate reference years")
    return data

def choose_model(rows):
    """Choose on previous rolling validation cases only; tie favors naive."""
    if len(rows) < 4:
        return "naive"
    errors = {"moving_average": [], "naive": []}
    for i in range(3, len(rows)):
        actual = rows[i][1]
        errors["moving_average"].append(abs(mean(v for _, v in rows[i-3:i])-actual))
        errors["naive"].append(abs(rows[i-1][1]-actual))
    return "moving_average" if mean(errors["moving_average"]) < mean(errors["naive"]) else "naive"

def backtest(rows):
    # Fixed 3-year moving average, compared with previous-year naive forecast.
    # Only years before each test year enter either prediction.
    predictions = []
    for i in range(5, len(rows)):
        actual = rows[i][1]
        estimate = mean(v for _, v in rows[i-3:i])
        naive = rows[i-1][1]
        selected = choose_model(rows[:i])
        predictions.append({"year": rows[i][0], "actual": actual, "moving_average": estimate, "naive": naive,
                            "selected": selected, "selected_estimate": estimate if selected == "moving_average" else naive})
    mae = mean(abs(r["moving_average"]-r["actual"]) for r in predictions)
    naive_mae = mean(abs(r["naive"]-r["actual"]) for r in predictions)
    selected_mae = mean(abs(r["selected_estimate"]-r["actual"]) for r in predictions)
    return {"cases": len(predictions), "mae_kg_10a": round(mae, 2), "naive_mae_kg_10a": round(naive_mae, 2),
            "selected_mae_kg_10a": round(selected_mae, 2), "final_model": choose_model(rows), "predictions": predictions}

def estimate(crop, area_m2):
    if not isinstance(crop, str) or crop not in CROPS:
        raise ValueError("지원하지 않는 작물입니다.")
    if isinstance(area_m2, bool) or not isinstance(area_m2, (int,float)) or not math.isfinite(area_m2) or not 0 < area_m2 <= 10_000_000:
        raise ValueError("재배면적은 0 초과 10,000,000㎡ 이하로 입력해 주세요.")
    rows = load_data()[crop]
    eval_result = backtest(rows)
    model = eval_result["final_model"]
    rate = mean(v for _, v in rows[-3:]) if model == "moving_average" else rows[-1][1]
    # Max historical backtest residual is a descriptive error envelope,
    # NOT an interval with statistical coverage or a farm-level guarantee.
    error = max(abs(r["selected_estimate"]-r["actual"]) for r in eval_result["predictions"])
    factor = area_m2 / 1000
    return {"crop": crop, "crop_name": CROPS[crop], "area_m2": area_m2,
            "reference_yield_kg_10a": round(rate, 2),
            "estimated_yield_kg": round(rate*factor, 2),
            "reference_low_kg": round(max(0,rate-error)*factor,2),
            "reference_high_kg": round((rate+error)*factor,2),
            "data_years": [2015,2024], "model_version":"national-"+model+"-v1",
            "backtest_mae_kg_10a":eval_result["selected_mae_kg_10a"], "moving_average_mae_kg_10a":eval_result["mae_kg_10a"],
            "naive_mae_kg_10a":eval_result["naive_mae_kg_10a"], "test_cases":eval_result["cases"],
            "source_url":SOURCES[crop], "scope":"national_reference_only",
            "warning":"전국 연간 통계 기반 참고 추정입니다. 2024년 이후 자료, 농가별 기상·품종·생육은 반영되지 않으며 실제 수확량 또는 예약 물량을 보장하지 않습니다."}

if __name__ == "__main__":
    import json
    print(json.dumps({k: backtest(v) for k,v in load_data().items()}, ensure_ascii=False, indent=2))
