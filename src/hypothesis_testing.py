
import os
import pandas as pd
import numpy as np
from scipy.stats import kruskal

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "cleaned")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", "reports")

os.makedirs(OUTPUT_DIR, exist_ok=True)

years = range(2018, 2026)
scores_by_year = {}

for year in years:
    file_path = os.path.join(DATA_DIR, f"cleaned_{year}.csv")

    if not os.path.exists(file_path):
        print(f"Không tìm thấy dữ liệu năm {year}")
        continue

    df = pd.read_csv(file_path)

    scores = pd.to_numeric(df["toan"], errors="coerce")
    scores = scores.dropna()
    scores = scores[(scores >= 0) & (scores <= 10)]

    if len(scores) > 0:
        scores_by_year[year] = scores

if len(scores_by_year) < 3:
    raise ValueError("Cần ít nhất 3 năm có dữ liệu để kiểm định.")

groups = list(scores_by_year.values())

statistic, p_value = kruskal(*groups)

n = sum(len(group) for group in groups)
k = len(groups)

epsilon_squared = max(
    0,
    (statistic - k + 1) / (n - k)
)

results = []

for year, scores in scores_by_year.items():
    results.append({
        "Nam": year,
        "So_thi_sinh": len(scores),
        "Mean": scores.mean(),
        "Median": scores.median(),
        "Std": scores.std()
    })

summary = pd.DataFrame(results)

summary.to_csv(
    os.path.join(OUTPUT_DIR, "kruskal_toan_summary.csv"),
    index=False,
    encoding="utf-8-sig"
)

with open(
    os.path.join(OUTPUT_DIR, "kruskal_toan_result.txt"),
    "w",
    encoding="utf-8"
) as f:
    f.write("KIEM DINH KRUSKAL-WALLIS - MON TOAN\n")
    f.write(f"So nhom nam: {k}\n")
    f.write(f"So thi sinh: {n:,}\n")
    f.write(f"H statistic: {statistic:.6f}\n")
    f.write(f"P-value: {p_value:.10g}\n")
    f.write(f"Epsilon squared: {epsilon_squared:.6f}\n")

    if p_value < 0.05:
        f.write(
            "\nKet luan: Co bang chung thong ke cho thay "
            "phan phoi diem Toan khac biet giua cac nam.\n"
        )
    else:
        f.write(
            "\nKet luan: Chua du bang chung thong ke de ket luan "
            "phan phoi diem Toan khac biet giua cac nam.\n"
        )

print(summary)
print("\nKruskal-Wallis statistic:", statistic)
print("P-value:", p_value)
print("Epsilon squared:", epsilon_squared)
