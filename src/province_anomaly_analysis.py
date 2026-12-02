
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data" / "cleaned"

OUTPUT_DIR = ROOT_DIR / "outputs"

REPORT_DIR = OUTPUT_DIR / "reports"

CHART_DIR = OUTPUT_DIR / "charts" / "province_anomaly"

YEARS = list(range(2018, 2026))

SUBJECT = "toan"

SUBJECT_NAME = "Toan"

ANOMALY_THRESHOLD = 3.5


# ==========================================
# 2. LOAD AND VALIDATE DATA
# ==========================================

def load_year_data(year):

    file_path = DATA_DIR / f"cleaned_{year}.csv"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Khong tim thay file: {file_path}"
        )

    df = pd.read_csv(
        file_path,
        usecols=["tinh", SUBJECT],
        dtype={"tinh": "string"}
    )

    df["tinh"] = df["tinh"].str.strip()

    df["tinh"] = df["tinh"].replace("", pd.NA)

    df[SUBJECT] = pd.to_numeric(
        df[SUBJECT],
        errors="coerce"
    )

    print(
        f"Da doc nam {year}: "
        f"{len(df):,} thi sinh"
    )

    return df


# ==========================================
# 3. CALCULATE PROVINCE MEAN SCORE
# ==========================================

def calculate_province_mean(df, year):

    valid_data = df.dropna(
        subset=["tinh", SUBJECT]
    ).copy()

    valid_data = valid_data[
        valid_data[SUBJECT].between(0, 10)
    ]

    grouped = valid_data.groupby("tinh")[SUBJECT]

    results = grouped.agg(
        Student_Count="count",
        Mean_Score="mean"
    ).reset_index()

    results["Year"] = year

    results = results.rename(
        columns={"tinh": "Province"}
    )

    return results[
        [
            "Year",
            "Province",
            "Student_Count",
            "Mean_Score"
        ]
    ]


# ==========================================
# 4. CALCULATE YEARLY SCORE CHANGES
# ==========================================

def calculate_yearly_changes(df):

    current = df.copy()

    previous = df.copy()

    previous["Year"] = previous["Year"] + 1

    previous = previous.rename(
        columns={
            "Student_Count": "Previous_Student_Count",
            "Mean_Score": "Previous_Mean_Score"
        }
    )

    changes = current.merge(
        previous[
            [
                "Year",
                "Province",
                "Previous_Student_Count",
                "Previous_Mean_Score"
            ]
        ],
        on=["Year", "Province"],
        how="inner",
        validate="one_to_one"
    )

    changes["Score_Change"] = (
        changes["Mean_Score"]
        - changes["Previous_Mean_Score"]
    )

    changes["Absolute_Change"] = (
        changes["Score_Change"].abs()
    )

    changes = changes.sort_values(
        ["Year", "Absolute_Change"],
        ascending=[True, False]
    )

    return changes


# ==========================================
# 5. CALCULATE ROBUST Z-SCORE
# ==========================================

def calculate_robust_zscore(df):

    result = df.copy()

    result["Year_Median"] = (
        result.groupby("Year")["Score_Change"]
        .transform("median")
    )

    result["Year_MAD"] = (
        result.groupby("Year")["Score_Change"]
        .transform(
            lambda x: (
                x - x.median()
            ).abs().median()
        )
    )

    result["Robust_Z"] = np.nan

    valid_mad = result["Year_MAD"] > 0

    result.loc[valid_mad, "Robust_Z"] = (
        0.6745
        * (
            result.loc[valid_mad, "Score_Change"]
            - result.loc[valid_mad, "Year_Median"]
        )
        / result.loc[valid_mad, "Year_MAD"]
    )

    result["Anomaly"] = (
        result["Robust_Z"].abs()
        > ANOMALY_THRESHOLD
    )

    result["Anomaly_Type"] = np.select(
        [
            result["Robust_Z"] > ANOMALY_THRESHOLD,
            result["Robust_Z"] < -ANOMALY_THRESHOLD
        ],
        [
            "Higher than yearly trend",
            "Lower than yearly trend"
        ],
        default="Normal"
    )

    return result


# ==========================================
# 6. CREATE ANOMALY CHART
# ==========================================

def create_anomaly_chart(df):

    fig, ax = plt.subplots(figsize=(13, 7))

    normal = df[~df["Anomaly"]]

    anomalies = df[df["Anomaly"]]

    ax.scatter(
        normal["Year"],
        normal["Robust_Z"],
        alpha=0.55,
        s=35,
        label="Normal"
    )

    ax.scatter(
        anomalies["Year"],
        anomalies["Robust_Z"],
        color="red",
        s=90,
        marker="x",
        linewidths=2,
        label="Potential Anomaly"
    )

    ax.axhline(
        ANOMALY_THRESHOLD,
        color="red",
        linestyle="--",
        label="Threshold +3.5"
    )

    ax.axhline(
        -ANOMALY_THRESHOLD,
        color="red",
        linestyle="--",
        label="Threshold -3.5"
    )

    ax.axhline(
        0,
        color="black",
        linewidth=1,
        alpha=0.5
    )

    for _, row in anomalies.iterrows():

        ax.annotate(
            str(row["Province"]),
            (
                row["Year"],
                row["Robust_Z"]
            ),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8
        )

    ax.set_title(
        "Province Score Change Anomaly Detection "
        "(Robust Z-score)",
        fontsize=13
    )

    ax.set_xlabel("Year")

    ax.set_ylabel("Robust Z-score")

    ax.set_xticks(
        sorted(df["Year"].unique())
    )

    ax.grid(
        True,
        linestyle="--",
        alpha=0.4
    )

    ax.legend()

    plt.tight_layout()

    output_file = (
        CHART_DIR / "province_anomaly_robust_zscore.png"
    )

    plt.savefig(
        output_file,
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        f"Da tao bieu do: {output_file.name}"
    )


# ==========================================
# 7. CREATE YEARLY SUMMARY
# ==========================================

def create_yearly_summary(df):

    summary = (
        df.groupby("Year")
        .agg(
            Province_Count=("Province", "count"),
            Median_Change=("Score_Change", "median"),
            Average_Change=("Score_Change", "mean"),
            Average_Absolute_Change=("Absolute_Change", "mean"),
            MAD=("Year_MAD", "first"),
            Anomaly_Count=("Anomaly", "sum")
        )
        .reset_index()
    )

    return summary


# ==========================================
# 8. CREATE SUMMARY REPORT
# ==========================================

def create_summary_report(df, summary):

    output_file = (
        REPORT_DIR / "province_anomaly_report.txt"
    )

    anomalies = df[
        df["Anomaly"]
    ].sort_values(
        "Robust_Z",
        key=lambda x: x.abs(),
        ascending=False
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "PROVINCE ANOMALY DETECTION REPORT\n"
        )

        f.write("=" * 75 + "\n")

        f.write(f"Subject: {SUBJECT_NAME}\n")

        f.write("Period: 2018 - 2025\n")

        f.write("Method: Robust Z-score\n")

        f.write(
            f"Anomaly threshold: "
            f"|Z| > {ANOMALY_THRESHOLD}\n"
        )

        f.write(
            "Score change = Current year mean "
            "- Previous year mean\n\n"
        )

        # GENERAL INFORMATION

        f.write("=" * 75 + "\n")

        f.write("1. GENERAL INFORMATION\n")

        f.write("=" * 75 + "\n")

        f.write(
            f"Total observations: {len(df)}\n"
        )

        f.write(
            f"Total years: {df['Year'].nunique()}\n"
        )

        f.write(
            f"Total anomaly cases: {len(anomalies)}\n"
        )

        f.write(
            f"Anomaly rate: "
            f"{len(anomalies) / len(df) * 100:.2f}%\n"
        )

        # YEARLY SUMMARY

        f.write("\n")

        f.write("=" * 75 + "\n")

        f.write("2. YEARLY STATISTICAL SUMMARY\n")

        f.write("=" * 75 + "\n")

        for _, row in summary.iterrows():

            f.write(
                f"\nYEAR {int(row['Year'])}\n"
            )

            f.write("-" * 50 + "\n")

            f.write(
                f"Number of provinces: "
                f"{int(row['Province_Count'])}\n"
            )

            f.write(
                f"Median score change: "
                f"{row['Median_Change']:.4f}\n"
            )

            f.write(
                f"Average score change: "
                f"{row['Average_Change']:.4f}\n"
            )

            f.write(
                f"Average absolute change: "
                f"{row['Average_Absolute_Change']:.4f}\n"
            )

            f.write(
                f"MAD: {row['MAD']:.4f}\n"
            )

            f.write(
                f"Anomaly count: "
                f"{int(row['Anomaly_Count'])}\n"
            )

        # ANOMALY DETAILS

        f.write("\n")

        f.write("=" * 75 + "\n")

        f.write("3. POTENTIAL ANOMALY CASES\n")

        f.write("=" * 75 + "\n")

        if anomalies.empty:

            f.write(
                "No cases exceeded the threshold.\n"
            )

        else:

            for _, row in anomalies.iterrows():

                f.write(
                    f"\nProvince {row['Province']} "
                    f"- Year {int(row['Year'])}\n"
                )

                f.write(
                    f"Previous mean: "
                    f"{row['Previous_Mean_Score']:.4f}\n"
                )

                f.write(
                    f"Current mean: "
                    f"{row['Mean_Score']:.4f}\n"
                )

                f.write(
                    f"Score change: "
                    f"{row['Score_Change']:+.4f}\n"
                )

                f.write(
                    f"Robust Z-score: "
                    f"{row['Robust_Z']:.4f}\n"
                )

                f.write(
                    f"Classification: "
                    f"{row['Anomaly_Type']}\n"
                )

                f.write(
                    f"Student count: "
                    f"{int(row['Student_Count']):,}\n"
                )

        # INTERPRETATION

        f.write("\n")

        f.write("=" * 75 + "\n")

        f.write("4. INTERPRETATION\n")

        f.write("=" * 75 + "\n")

        f.write(
            "Robust Z-score identifies provinces whose "
            "yearly score changes differ substantially "
            "from the median change of other provinces "
            "in the same year.\n\n"
        )

        f.write(
            "A positive Robust Z-score indicates a change "
            "higher than the yearly median. A negative "
            "score indicates a change lower than the "
            "yearly median.\n\n"
        )

        f.write(
            "Cases exceeding the threshold are statistical "
            "signals requiring further investigation. "
            "They do not establish examination fraud "
            "or other misconduct.\n"
        )

        f.write(
            "\nLimitations: Results depend on the "
            "availability and comparability of yearly data. "
            "Changes in exam difficulty, candidate composition "
            "and other common factors should be considered "
            "before drawing conclusions.\n"
        )

    print(
        f"Da tao bao cao: {output_file.name}"
    )


# ==========================================
# 9. MAIN PROGRAM
# ==========================================

def main():

    all_results = []

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    CHART_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)

    print("PROVINCE ANOMALY DETECTION")

    print("=" * 70)

    # STEP 1: PROVINCE MEAN SCORE

    print("\nSTEP 1: CALCULATE PROVINCE MEAN SCORE")

    for year in YEARS:

        print(f"\nProcessing year {year}...")

        df = load_year_data(year)

        results = calculate_province_mean(
            df,
            year
        )

        all_results.append(results)

        print(
            f"Provinces: {len(results)}"
        )

        del df

    if not all_results:

        raise ValueError(
            "Khong co du lieu de phan tich."
        )

    result_df = pd.concat(
        all_results,
        ignore_index=True
    )

    result_df = result_df.sort_values(
        ["Province", "Year"]
    )

    mean_file = (
        REPORT_DIR / "province_mean_scores.csv"
    )

    result_df.to_csv(
        mean_file,
        index=False,
        encoding="utf-8-sig"
    )

    # STEP 2: YEARLY CHANGES

    print("\nSTEP 2: CALCULATE YEARLY CHANGES")

    changes_df = calculate_yearly_changes(
        result_df
    )

    changes_file = (
        REPORT_DIR / "province_yearly_changes.csv"
    )

    changes_df.to_csv(
        changes_file,
        index=False,
        encoding="utf-8-sig"
    )

    print(
        f"Yearly comparisons: {len(changes_df)}"
    )

    # STEP 3: ROBUST Z-SCORE

    print("\nSTEP 3: CALCULATE ROBUST Z-SCORE")

    anomaly_df = calculate_robust_zscore(
        changes_df
    )

    anomaly_file = (
        REPORT_DIR / "province_anomaly_results.csv"
    )

    anomaly_df.to_csv(
        anomaly_file,
        index=False,
        encoding="utf-8-sig"
    )

    print(
        f"Potential anomalies: "
        f"{int(anomaly_df['Anomaly'].sum())}"
    )

    # STEP 4: YEARLY SUMMARY

    print("\nSTEP 4: CREATE YEARLY SUMMARY")

    summary_df = create_yearly_summary(
        anomaly_df
    )

    summary_file = (
        REPORT_DIR / "province_anomaly_summary.csv"
    )

    summary_df.to_csv(
        summary_file,
        index=False,
        encoding="utf-8-sig"
    )

    # STEP 5: CREATE CHART

    print("\nSTEP 5: CREATE ANOMALY CHART")

    create_anomaly_chart(
        anomaly_df
    )

    # STEP 6: CREATE REPORT

    print("\nSTEP 6: CREATE REPORT")

    create_summary_report(
        anomaly_df,
        summary_df
    )

    # FINAL SUMMARY

    print("\n" + "=" * 70)

    print("ANALYSIS COMPLETED")

    print("=" * 70)

    print(
        f"Total observations: {len(anomaly_df)}"
    )

    print(
        f"Total provinces: "
        f"{anomaly_df['Province'].nunique()}"
    )

    print(
        f"Total years: "
        f"{anomaly_df['Year'].nunique()}"
    )

    print(
        f"Potential anomalies: "
        f"{int(anomaly_df['Anomaly'].sum())}"
    )

    print("\nOUTPUT FILES:")

    print("- province_mean_scores.csv")

    print("- province_yearly_changes.csv")

    print("- province_anomaly_results.csv")

    print("- province_anomaly_summary.csv")

    print("- province_anomaly_report.txt")

    print("- province_anomaly_robust_zscore.png")


if __name__ == "__main__":
    main()
