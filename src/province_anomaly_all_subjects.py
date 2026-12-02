from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "cleaned"
OUTPUT_DIR = ROOT_DIR / "outputs"
CHART_DIR = OUTPUT_DIR / "charts" / "province_anomaly_all_subjects"
REPORT_DIR = OUTPUT_DIR / "reports"

YEARS = list(range(2018, 2026))
SUBJECTS = {
    "toan": "Toán",
    "ngu_van": "Ngữ văn",
    "ngoai_ngu": "Ngoại ngữ",
    "vat_li": "Vật lí",
    "hoa_hoc": "Hóa học",
    "sinh_hoc": "Sinh học",
    "lich_su": "Lịch sử",
    "dia_li": "Địa lí",
    "gdcd": "GDCD",
}
GDCD_LAST_YEAR = 2024
ANOMALY_THRESHOLD = 3.5


def load_year_data(year):
    path = DATA_DIR / f"cleaned_{year}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu: {path}")

    columns = ["tinh"] + list(SUBJECTS)
    df = pd.read_csv(path, usecols=lambda col: col in columns, dtype={"tinh": "string"})
    if "tinh" not in df.columns:
        raise ValueError(f"File {path.name} không có cột 'tinh'.")

    df["tinh"] = df["tinh"].str.strip().replace("", pd.NA)
    for subject in SUBJECTS:
        if subject in df.columns:
            df[subject] = pd.to_numeric(df[subject], errors="coerce")
            df.loc[~df[subject].between(0, 10), subject] = np.nan
    return df


def province_statistics(df, year, subject):
    if subject not in df.columns:
        return pd.DataFrame()

    valid = df[["tinh", subject]].dropna()
    if valid.empty:
        return pd.DataFrame()

    grouped = valid.groupby("tinh")[subject]
    result = grouped.agg(
        Student_Count="count",
        Mean="mean",
        Std="std",
    )
    quantiles = grouped.quantile([0.10, 0.50, 0.90]).unstack()
    quantiles.columns = ["P10", "P50", "P90"]
    result = result.join(quantiles).reset_index()
    result["Year"] = year
    result["Province"] = result["tinh"].astype(str)
    result["Subject"] = subject
    result["Subject_Name"] = SUBJECTS[subject]
    return result.drop(columns=["tinh"])


def robust_z_score(values):
    values = pd.to_numeric(values, errors="coerce")
    median = values.median()
    mad = (values - median).abs().median()
    if pd.isna(mad) or np.isclose(mad, 0):
        return pd.Series(np.nan, index=values.index), median, mad
    return 0.6745 * (values - median) / mad, median, mad


def build_comparisons(yearly_stats):
    records = []

    for subject in SUBJECTS:
        subject_data = yearly_stats[yearly_stats["Subject"] == subject]
        available_years = [y for y in YEARS if not (subject == "gdcd" and y > GDCD_LAST_YEAR)]

        for year in available_years:
            if year == YEARS[0]:
                continue

            previous = subject_data[subject_data["Year"] == year - 1].copy()
            current = subject_data[subject_data["Year"] == year].copy()
            if previous.empty or current.empty:
                continue

            previous = previous.drop(columns=["Year", "Subject", "Subject_Name"])
            current = current.drop(columns=["Year", "Subject", "Subject_Name"])
            merged = previous.merge(current, on="Province", suffixes=("_Previous", "_Current"))

            if merged.empty:
                continue

            for metric in ["Mean", "Std", "P10", "P50", "P90", "Student_Count"]:
                merged[f"Change_{metric}"] = (
                    merged[f"{metric}_Current"] - merged[f"{metric}_Previous"]
                )

            merged["Change_Student_Count_Pct"] = np.where(
                merged["Student_Count_Previous"] > 0,
                merged["Change_Student_Count"] / merged["Student_Count_Previous"] * 100,
                np.nan,
            )
            merged["Year"] = year
            merged["Previous_Year"] = year - 1
            merged["Subject"] = subject
            merged["Subject_Name"] = SUBJECTS[subject]

            z, median_change, mad = robust_z_score(merged["Change_Mean"])
            merged["Robust_Z_Mean"] = z
            merged["Yearly_Median_Change_Mean"] = median_change
            merged["Yearly_MAD_Change_Mean"] = mad
            merged["Is_Anomaly"] = merged["Robust_Z_Mean"].abs() > ANOMALY_THRESHOLD
            merged["Anomaly_Direction"] = np.select(
                [merged["Robust_Z_Mean"] > ANOMALY_THRESHOLD,
                 merged["Robust_Z_Mean"] < -ANOMALY_THRESHOLD],
                ["Higher than yearly trend", "Lower than yearly trend"],
                default="Normal",
            )

            records.append(merged)

    if not records:
        return pd.DataFrame()
    return pd.concat(records, ignore_index=True)


def create_charts(df):
    if df.empty:
        return

    summary = (
        df.groupby(["Subject_Name", "Year"], as_index=False)
        .agg(
            Comparisons=("Province", "count"),
            Anomaly_Count=("Is_Anomaly", "sum"),
            Median_Mean_Change=("Change_Mean", "median"),
            Mean_Absolute_Change=("Change_Mean", lambda x: x.abs().mean()),
        )
    )
    summary["Anomaly_Rate_Pct"] = summary["Anomaly_Count"] / summary["Comparisons"] * 100

    pivot = summary.pivot(index="Subject_Name", columns="Year", values="Anomaly_Count")
    fig, ax = plt.subplots(figsize=(12, 6))
    image = ax.imshow(pivot.fillna(0).values, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_title("Số tín hiệu bất thường theo môn và năm")
    ax.set_xlabel("Năm")
    ax.set_ylabel("Môn học")
    fig.colorbar(image, ax=ax, label="Số tỉnh được gắn cờ")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "anomaly_heatmap.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 6))
    summary.pivot(index="Year", columns="Subject_Name", values="Anomaly_Count").plot(
        kind="bar", ax=ax
    )
    ax.set_title("Số tín hiệu bất thường theo năm và môn học")
    ax.set_xlabel("Năm")
    ax.set_ylabel("Số tỉnh")
    ax.legend(title="Môn học", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "anomaly_by_year.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 6))
    summary.groupby("Subject_Name")["Anomaly_Count"].sum().sort_values().plot(
        kind="barh", ax=ax
    )
    ax.set_title("Tổng số tín hiệu bất thường theo môn (2019–2025)")
    ax.set_xlabel("Số trường hợp")
    ax.set_ylabel("Môn học")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "anomaly_by_subject.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    change_summary = (
        df.groupby(["Year", "Subject_Name"])["Change_Mean"]
        .apply(lambda x: x.abs().median())
        .unstack()
    )
    fig, ax = plt.subplots(figsize=(12, 6))
    change_summary.plot(ax=ax, marker="o")
    ax.set_title("Mức thay đổi trung vị tuyệt đối của điểm trung bình theo tỉnh")
    ax.set_xlabel("Năm")
    ax.set_ylabel("|Thay đổi điểm trung bình|")
    ax.legend(title="Môn học", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "distribution_changes.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_reports(df, yearly_stats):
    detail_path = REPORT_DIR / "all_subjects_anomaly_results.csv"
    summary_path = REPORT_DIR / "all_subjects_anomaly_summary.csv"
    report_path = REPORT_DIR / "all_subjects_anomaly_report.txt"

    df.to_csv(detail_path, index=False, encoding="utf-8-sig")

    if df.empty:
        summary = pd.DataFrame()
    else:
        summary = (
            df.groupby(["Subject", "Subject_Name", "Year"], as_index=False)
            .agg(
                Province_Comparisons=("Province", "count"),
                Anomaly_Count=("Is_Anomaly", "sum"),
                Median_Change_Mean=("Change_Mean", "median"),
                Mean_Change_Mean=("Change_Mean", "mean"),
                MAD_Change_Mean=("Change_Mean", lambda x: (x - x.median()).abs().median()),
                Median_Change_P10=("Change_P10", "median"),
                Median_Change_P50=("Change_P50", "median"),
                Median_Change_P90=("Change_P90", "median"),
                Median_Change_Std=("Change_Std", "median"),
            )
        )
        summary["Anomaly_Rate_Pct"] = (
            summary["Anomaly_Count"] / summary["Province_Comparisons"] * 100
        )
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("BAO CAO PHAT HIEN BIEN DONG BAT THUONG THEO TINH VA MON HOC\n")
        f.write("=" * 78 + "\n")
        f.write("Pham vi: 2018–2025; GDCD chi tinh den 2024.\n")
        f.write("Chi so phat hien: Robust Z-score cua thay doi diem trung binh.\n")
        f.write(f"Nguong danh dau: |Z| > {ANOMALY_THRESHOLD}.\n")
        f.write("Cac chi so mo ta bo sung: P10, P50, P90, do lech chuan va so thi sinh.\n\n")
        f.write("Luu y: Tin hieu thong ke khong phai bang chung gian lan. Ket qua can duoc xem xet ")
        f.write("cung do kho de, thay doi co cau thi sinh va tinh day du cua du lieu.\n")
        f.write("Nam 2020 co 62 tinh trong bao cao du lieu da kiem tra truoc do; can luu y ")
        f.write("khi so sanh voi cac nam co 63 tinh.\n\n")

        if summary.empty:
            f.write("Khong co cap nam-mon nao du dieu kien de so sanh.\n")
        else:
            f.write("TONG HOP THEO MON VA NAM\n")
            f.write("-" * 78 + "\n")
            f.write(summary.to_string(index=False))
            f.write("\n\nCAC TRUONG HOP DUOC GAN CO\n")
            f.write("-" * 78 + "\n")
            anomalies = df[df["Is_Anomaly"]].sort_values(
                ["Subject", "Year", "Robust_Z_Mean"],
                key=lambda s: s.abs() if s.name == "Robust_Z_Mean" else s,
                ascending=[True, True, False],
            )
            if anomalies.empty:
                f.write("Khong co truong hop vuot nguong.\n")
            else:
                columns = [
                    "Subject_Name", "Province", "Previous_Year", "Year",
                    "Change_Mean", "Robust_Z_Mean", "Change_P10",
                    "Change_P50", "Change_P90", "Change_Std",
                    "Student_Count_Current",
                ]
                f.write(anomalies[columns].to_string(index=False))
                f.write("\n")

    print(f"Đã lưu: {detail_path}")
    print(f"Đã lưu: {summary_path}")
    print(f"Đã lưu: {report_path}")


def main():
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    all_yearly = []
    for year in YEARS:
        print(f"Đang đọc dữ liệu năm {year}...")
        year_df = load_year_data(year)

        for subject in SUBJECTS:
            if subject == "gdcd" and year > GDCD_LAST_YEAR:
                continue
            stats = province_statistics(year_df, year, subject)
            if not stats.empty:
                all_yearly.append(stats)

    if not all_yearly:
        raise RuntimeError("Không tạo được thống kê tỉnh-môn-năm từ dữ liệu đầu vào.")

    yearly_stats = pd.concat(all_yearly, ignore_index=True)
    comparisons = build_comparisons(yearly_stats)

    if comparisons.empty:
        raise RuntimeError("Không có dữ liệu ghép cặp giữa hai năm liên tiếp.")

    create_charts(comparisons)
    write_reports(comparisons, yearly_stats)

    print("\nHOÀN THÀNH PHÂN TÍCH BẤT THƯỜNG ĐA MÔN")
    print(f"Số dòng so sánh: {len(comparisons):,}")
    print(f"Số tín hiệu vượt ngưỡng: {int(comparisons['Is_Anomaly'].sum()):,}")
    print(f"Thư mục biểu đồ: {CHART_DIR}")
    print(f"Thư mục báo cáo: {REPORT_DIR}")


if __name__ == "__main__":
    main()
