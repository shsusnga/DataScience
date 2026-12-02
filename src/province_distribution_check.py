
from pathlib import Path
import pandas as pd
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "cleaned"
REPORT_DIR = ROOT_DIR / "outputs" / "reports"

ANOMALY_FILE = REPORT_DIR / "province_anomaly_results.csv"
OUTPUT_FILE = REPORT_DIR / "province_anomaly_distribution_check.csv"
REPORT_FILE = REPORT_DIR / "province_anomaly_distribution_report.txt"

METRICS = [
    "Student_Count",
    "Mean",
    "Std",
    "P10",
    "P25",
    "P50",
    "P75",
    "P90",
    "IQR"
]


def normalize_code(value):
    if pd.isna(value):
        return None

    value = str(value).strip()

    try:
        return str(int(float(value)))
    except ValueError:
        return value


def find_column(df, candidates):
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
    raise ValueError(f"Không tìm thấy cột phù hợp. Các cột hiện có: {list(df.columns)}")


def load_year_data(year):
    file_path = DATA_DIR / f"cleaned_{year}.csv"

    if not file_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file: {file_path}")

    df = pd.read_csv(file_path)

    province_col = find_column(
        df,
        ["tinh", "ma_tinh", "matinh", "province", "Province"]
    )

    score_col = find_column(
        df,
        ["toan", "Toan", "TOAN", "math", "Math"]
    )

    df["_province_code"] = df[province_col].apply(normalize_code)
    df["_score"] = pd.to_numeric(df[score_col], errors="coerce")

    return df


def calculate_metrics(scores):
    scores = pd.to_numeric(scores, errors="coerce").dropna()

    if len(scores) == 0:
        return {
            "Student_Count": 0,
            "Mean": np.nan,
            "Std": np.nan,
            "P10": np.nan,
            "P25": np.nan,
            "P50": np.nan,
            "P75": np.nan,
            "P90": np.nan,
            "IQR": np.nan
        }

    p10 = scores.quantile(0.10)
    p25 = scores.quantile(0.25)
    p50 = scores.quantile(0.50)
    p75 = scores.quantile(0.75)
    p90 = scores.quantile(0.90)

    return {
        "Student_Count": len(scores),
        "Mean": scores.mean(),
        "Std": scores.std(),
        "P10": p10,
        "P25": p25,
        "P50": p50,
        "P75": p75,
        "P90": p90,
        "IQR": p75 - p25
    }


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    anomalies = pd.read_csv(ANOMALY_FILE)

    required_columns = ["Year", "Province", "Anomaly"]
    for col in required_columns:
        if col not in anomalies.columns:
            raise ValueError(f"Thiếu cột {col} trong file anomaly results.")

    anomalies["Anomaly"] = (
        anomalies["Anomaly"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
    )

    anomalies = anomalies[anomalies["Anomaly"]].copy()

    if anomalies.empty:
        print("Không tìm thấy trường hợp bất thường.")
        return

    anomalies["Province_Code"] = anomalies["Province"].apply(normalize_code)
    anomalies["Year"] = pd.to_numeric(anomalies["Year"], errors="raise").astype(int)

    years_needed = set(anomalies["Year"].tolist())
    years_needed.update((anomalies["Year"] - 1).tolist())

    yearly_data = {
        year: load_year_data(year)
        for year in sorted(years_needed)
    }

    results = []

    for _, anomaly in anomalies.iterrows():
        year = int(anomaly["Year"])
        previous_year = year - 1
        province = anomaly["Province_Code"]

        previous_df = yearly_data[previous_year]
        current_df = yearly_data[year]

        previous_scores = previous_df.loc[
            previous_df["_province_code"] == province,
            "_score"
        ]

        current_scores = current_df.loc[
            current_df["_province_code"] == province,
            "_score"
        ]

        previous_metrics = calculate_metrics(previous_scores)
        current_metrics = calculate_metrics(current_scores)

        row = {
            "Province": anomaly["Province"],
            "Province_Code": province,
            "Previous_Year": previous_year,
            "Current_Year": year,
            "Robust_Z": anomaly.get("Robust_Z", np.nan),
            "Anomaly_Type": anomaly.get("Anomaly_Type", "")
        }

        for metric in METRICS:
            row[f"Previous_{metric}"] = previous_metrics[metric]
            row[f"Current_{metric}"] = current_metrics[metric]

            if metric != "Student_Count":
                row[f"Change_{metric}"] = (
                    current_metrics[metric] - previous_metrics[metric]
                )

        quantile_changes = [
            row.get(f"Change_{q}", np.nan)
            for q in ["P10", "P25", "P50", "P75", "P90"]
        ]

        valid_changes = [x for x in quantile_changes if pd.notna(x)]

        if len(valid_changes) == 0:
            interpretation = "Không đủ dữ liệu để so sánh"
        elif all(x > 0 for x in valid_changes):
            interpretation = "Toàn bộ các mốc phân vị đều tăng"
        elif all(x < 0 for x in valid_changes):
            interpretation = "Toàn bộ các mốc phân vị đều giảm"
        elif all(x >= 0 for x in valid_changes) and any(x > 0 for x in valid_changes):
            interpretation = "Phần lớn phân phối tăng hoặc có mốc không đổi"
        elif all(x <= 0 for x in valid_changes) and any(x < 0 for x in valid_changes):
            interpretation = "Phần lớn phân phối giảm hoặc có mốc không đổi"
        else:
            interpretation = "Biến động không đồng đều giữa các nhóm điểm"

        row["Distribution_Interpretation"] = interpretation
        results.append(row)

    result_df = pd.DataFrame(results)
    result_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    lines = []
    lines.append("BAO CAO KIEM TRA PHAN PHOI DIEM CUA CAC TINH BAT THUONG")
    lines.append("=" * 75)
    lines.append(f"So truong hop bat thuong: {len(result_df)}")
    lines.append("Cac chi so duoc tinh: Mean, Std, P10, P25, P50, P75, P90, IQR")
    lines.append("")

    for _, row in result_df.iterrows():
        lines.append("-" * 75)
        lines.append(
            f"Tinh {row['Province']} | "
            f"{row['Previous_Year']} -> {row['Current_Year']}"
        )
        lines.append(f"Robust Z-score: {row['Robust_Z']}")
        lines.append(f"Loai bat thuong: {row['Anomaly_Type']}")
        lines.append(f"Nhan xet phan phoi: {row['Distribution_Interpretation']}")
        lines.append("")

        for metric in ["Mean", "P10", "P25", "P50", "P75", "P90", "IQR"]:
            previous = row[f"Previous_{metric}"]
            current = row[f"Current_{metric}"]
            change = row[f"Change_{metric}"]

            lines.append(
                f"{metric}: {previous:.4f} -> {current:.4f} "
                f"(thay doi: {change:+.4f})"
            )

        lines.append(
            f"So thi sinh: {int(row['Previous_Student_Count'])} -> "
            f"{int(row['Current_Student_Count'])}"
        )
        lines.append("")

    lines.append("=" * 75)
    lines.append("LUU Y:")
    lines.append(
        "Robust Z-score chi phat hien bien dong tuong doi so voi cac tinh khac."
    )
    lines.append(
        "Phan tich phan phoi giup mo ta nhom diem nao bien dong, "
        "khong tu no chung minh nguyen nhan hay hanh vi gian lan."
    )

    REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")

    print("Đã hoàn thành kiểm tra phân phối điểm.")
    print(f"Số trường hợp: {len(result_df)}")
    print(f"CSV: {OUTPUT_FILE}")
    print(f"Report: {REPORT_FILE}")


if __name__ == "__main__":
    main()
