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

CHART_DIR = OUTPUT_DIR / "charts" / "province_gap"

REPORT_DIR = OUTPUT_DIR / "reports"

YEARS = list(range(2018, 2026))

SUBJECTS = [
    "toan",
    "ngu_van",
    "ngoai_ngu",
    "vat_li",
    "hoa_hoc",
    "sinh_hoc",
    "lich_su",
    "dia_li",
    "gdcd"
]

# [SUA] Cac mon co du lieu du 8 nam (2018-2025).
# GDCD khong co o 2025 (doi sang Giao duc kinh te va phap luat)
# nen khong dua vao trung binh chung de cac nam so sanh duoc voi nhau.
COMMON_SUBJECTS = [s for s in SUBJECTS if s != "gdcd"]

SUBJECT_NAMES = {
    "toan": "Toan",
    "ngu_van": "Ngu Van",
    "ngoai_ngu": "Ngoai Ngu",
    "vat_li": "Vat Li",
    "hoa_hoc": "Hoa Hoc",
    "sinh_hoc": "Sinh Hoc",
    "lich_su": "Lich Su",
    "dia_li": "Dia Li",
    "gdcd": "GDCD"
}

CHART_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD AND VALIDATE DATA
# ==========================================

def load_year_data(year):

    file_path = DATA_DIR / f"cleaned_{year}.csv"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Khong tim thay file: {file_path}"
        )

    required_columns = ["tinh"] + SUBJECTS

    df = pd.read_csv(
        file_path,
        usecols=required_columns,
        dtype={"tinh": "string"}
    )

    df["tinh"] = df["tinh"].str.strip()

    df["tinh"] = df["tinh"].replace("", pd.NA)

    for subject in SUBJECTS:

        df[subject] = pd.to_numeric(
            df[subject],
            errors="coerce"
        )

    print(
        f"Da doc nam {year}: "
        f"{len(df):,} thi sinh"
    )

    return df


# ==========================================
# 3. CALCULATE P90 - P10
# ==========================================

def calculate_province_gap(df, year):

    results = []

    valid_provinces = df["tinh"].notna()

    for subject in SUBJECTS:

        print(
            f"  Dang phan tich "
            f"{SUBJECT_NAMES[subject]}..."
        )

        valid_scores = (
            df.loc[
                valid_provinces,
                ["tinh", subject]
            ]
            .dropna(subset=[subject])
        )

        valid_scores = valid_scores[
            valid_scores[subject].between(0, 10)
        ]

        if valid_scores.empty:
            print(
                f"    Bo qua {SUBJECT_NAMES[subject]} "
                f"nam {year}: khong co diem hop le"
            )
            continue

        grouped = valid_scores.groupby(
            "tinh"
        )[subject]

        counts = grouped.count()

        quantiles = grouped.quantile(
            [0.10, 0.90]
        ).unstack()

        for province in quantiles.index:

            p10 = quantiles.loc[province, 0.10]
            p90 = quantiles.loc[province, 0.90]

            if pd.isna(p10) or pd.isna(p90):
                continue

            results.append({
                "Year": year,
                "Province": str(province),
                "Subject": subject,
                "Subject_Name": SUBJECT_NAMES[subject],
                "Student_Count": int(counts.loc[province]),
                "P10": float(p10),
                "P90": float(p90),
                "P90_P10": float(p90 - p10)
            })

    return results


# ==========================================
# 4. CREATE HEATMAP
# ==========================================

def create_heatmaps(df):

    for subject in SUBJECTS:

        subject_data = df[
            df["Subject"] == subject
        ]

        if subject_data.empty:
            continue

        pivot = subject_data.pivot(
            index="Province",
            columns="Year",
            values="P90_P10"
        )

        pivot = pivot.reindex(
            columns=YEARS
        )

        pivot = pivot.sort_index(
            key=lambda index: pd.to_numeric(
                index,
                errors="coerce"
            )
        )

        fig_height = max(
            8,
            len(pivot) * 0.28
        )

        fig, ax = plt.subplots(
            figsize=(12, fig_height)
        )

        image = ax.imshow(
            pivot.values,
            aspect="auto",
            cmap="YlOrRd",
            interpolation="nearest"
        )

        ax.set_xticks(
            range(len(pivot.columns))
        )

        ax.set_xticklabels(
            pivot.columns
        )

        ax.set_yticks(
            range(len(pivot.index))
        )

        ax.set_yticklabels(
            pivot.index,
            fontsize=7
        )

        ax.set_xlabel("Nam thi")
        ax.set_ylabel("Ma tinh")

        # [SUA] Ghi chu rieng cho cac mon thieu du lieu mot so nam
        missing_years = [
            y for y in YEARS
            if pivot[y].isna().all()
        ]

        title = (
            f"P90-P10 Gap by Province - "
            f"{SUBJECT_NAMES[subject]}"
        )

        if missing_years:
            title += (
                "\n(Khong co du lieu: "
                + ", ".join(str(y) for y in missing_years)
                + ")"
            )

        ax.set_title(title)

        colorbar = fig.colorbar(
            image,
            ax=ax
        )

        colorbar.set_label(
            "Khoang cach P90 - P10"
        )

        plt.tight_layout()

        output_file = (
            CHART_DIR /
            f"province_gap_{subject}.png"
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
# 5. CREATE SUMMARY CHARTS
# ==========================================

def create_summary_charts(df):

    # Trung binh theo tung mon: giu nguyen, GDCD chi co 2018-2024
    subject_year = (
        df.groupby(
            ["Year", "Subject", "Subject_Name"]
        )["P90_P10"]
        .mean()
        .reset_index()
    )

    # [SUA] Trung binh chung chi tinh tren 8 mon co du lieu ca 8 nam
    overall_year = (
        df[df["Subject"].isin(COMMON_SUBJECTS)]
        .groupby("Year")["P90_P10"]
        .mean()
        .reset_index()
    )

    # --------------------------------------
    # CHART 1: OVERALL TREND
    # --------------------------------------

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.plot(
        overall_year["Year"],
        overall_year["P90_P10"],
        marker="o",
        linewidth=2.5,
        markersize=8
    )

    # [SUA] Tieu de ghi ro 8 mon chung
    ax.set_title(
        "Average P90-P10 Gap Across Provinces - "
        "8 Common Subjects (2018-2025)",
        fontsize=13
    )

    ax.set_xlabel("Nam thi")
    ax.set_ylabel("P90-P10 trung binh")

    ax.set_xticks(YEARS)

    ax.grid(
        True,
        linestyle="--",
        alpha=0.5
    )

    for _, row in overall_year.iterrows():

        ax.annotate(
            f"{row['P90_P10']:.2f}",
            (row["Year"], row["P90_P10"]),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=9
        )

    plt.tight_layout()

    output_file = (
        CHART_DIR /
        "province_gap_overall_trend.png"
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

    # --------------------------------------
    # CHART 2: SUBJECT COMPARISON
    # --------------------------------------

    fig, ax = plt.subplots(figsize=(13, 7))

    for subject in SUBJECTS:

        subject_data = subject_year[
            subject_year["Subject"] == subject
        ].sort_values("Year")

        if subject_data.empty:
            continue

        ax.plot(
            subject_data["Year"],
            subject_data["P90_P10"],
            marker="o",
            linewidth=2,
            markersize=5,
            label=SUBJECT_NAMES[subject]
        )

    # [SUA] Tieu de ghi ro GDCD chi co 2018-2024
    ax.set_title(
        "P90-P10 Gap Comparison by Subject "
        "(GDCD: 2018-2024 only)",
        fontsize=13
    )

    ax.set_xlabel("Nam thi")
    ax.set_ylabel("P90-P10 trung binh giua cac tinh")

    ax.set_xticks(YEARS)

    ax.grid(
        True,
        linestyle="--",
        alpha=0.5
    )

    ax.legend(
        title="Mon hoc",
        bbox_to_anchor=(1.02, 1),
        loc="upper left"
    )

    plt.tight_layout()

    output_file = (
        CHART_DIR /
        "province_gap_subject_comparison.png"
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


def create_summary_report(df):

    output_file = (
        REPORT_DIR /
        "province_gap_report.txt"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "PHAN TICH CHENH LECH DIEM THI GIUA CAC TINH\n"
        )

        f.write("=" * 75 + "\n")

        f.write(
            "Phuong phap: P90 - P10\n"
        )

        f.write(
            "Pham vi: 2018 - 2025\n"
        )

        f.write(
            "Gia tri diem hop le: 0 den 10\n"
        )

        # [SUA] Ghi chu ve GDCD va pham vi trung binh chung
        f.write(
            "Luu y: Mon GDCD chi co du lieu 2018 - 2024 "
            "(nam 2025 mon nay doi sang Giao duc kinh te "
            "va phap luat, khong dua vao so sanh).\n"
        )

        f.write(
            "Xu huong chung (trung binh cac mon) chi tinh tren "
            f"{len(COMMON_SUBJECTS)} mon co du lieu ca 8 nam.\n\n"
        )

        # [SUA] Bang xu huong chung theo nam (8 mon chung)
        overall = (
            df[df["Subject"].isin(COMMON_SUBJECTS)]
            .groupby("Year")["P90_P10"]
            .mean()
        )

        f.write("P90-P10 TRUNG BINH CHUNG (8 MON) THEO NAM:\n")

        for year, value in overall.items():
            f.write(f"  {year}: {value:.4f}\n")

        for subject in SUBJECTS:

            subject_data = df[
                df["Subject"] == subject
            ]

            if subject_data.empty:
                continue

            f.write("\n")
            f.write("=" * 75 + "\n")

            f.write(
                f"MON: {SUBJECT_NAMES[subject]}\n"
            )

            f.write("=" * 75 + "\n")

            for year in YEARS:

                year_data = subject_data[
                    subject_data["Year"] == year
                ]

                if year_data.empty:
                    continue

                f.write(f"\nNAM {year}\n")
                f.write("-" * 50 + "\n")

                f.write(
                    f"So tinh co du lieu: "
                    f"{len(year_data)}\n"
                )

                f.write(
                    f"So thi sinh: "
                    f"{year_data['Student_Count'].sum():,}\n"
                )

                f.write(
                    f"P90-P10 trung binh giua cac tinh: "
                    f"{year_data['P90_P10'].mean():.4f}\n"
                )

                f.write(
                    f"P90-P10 trung vi giua cac tinh: "
                    f"{year_data['P90_P10'].median():.4f}\n"
                )

                top = year_data.nlargest(
                    5,
                    "P90_P10"
                )

                bottom = year_data.nsmallest(
                    5,
                    "P90_P10"
                )

                f.write(
                    "\n5 TINH CO KHOANG CACH LON NHAT:\n"
                )

                for _, row in top.iterrows():

                    f.write(
                        f"Tinh {row['Province']}: "
                        f"P10={row['P10']:.2f}, "
                        f"P90={row['P90']:.2f}, "
                        f"Gap={row['P90_P10']:.2f}, "
                        f"N={row['Student_Count']:,}\n"
                    )

                f.write(
                    "\n5 TINH CO KHOANG CACH NHO NHAT:\n"
                )

                for _, row in bottom.iterrows():

                    f.write(
                        f"Tinh {row['Province']}: "
                        f"P10={row['P10']:.2f}, "
                        f"P90={row['P90']:.2f}, "
                        f"Gap={row['P90_P10']:.2f}, "
                        f"N={row['Student_Count']:,}\n"
                    )

    print(
        f"\nDa luu bao cao: {output_file}"
    )


# ==========================================
# 6. MAIN PROGRAM
# ==========================================

def main():

    all_results = []

    print("=" * 70)
    print("PROVINCE GAP ANALYSIS - P90 P10")
    print("=" * 70)

    for year in YEARS:

        print(f"\n{'=' * 50}")
        print(f"PHAN TICH NAM {year}")
        print(f"{'=' * 50}")

        df = load_year_data(year)

        results = calculate_province_gap(
            df,
            year
        )

        all_results.extend(results)

        del df

    if not all_results:
        raise ValueError(
            "Khong co ket qua phan tich."
        )

    result_df = pd.DataFrame(
        all_results
    )

    result_df = result_df.sort_values(
        ["Subject", "Year", "Province"]
    )

    csv_path = (
        REPORT_DIR /
        "province_gap_results.csv"
    )

    result_df.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(
        f"\nDa luu CSV: {csv_path}"
    )

    create_heatmaps(
        result_df
    )

    create_summary_charts(
        result_df
    )

    create_summary_report(
        result_df
    )

    print("\n" + "=" * 70)
    print("HOAN THANH PROVINCE GAP ANALYSIS")
    print("=" * 70)

    print(
        f"Tong so dong ket qua: "
        f"{len(result_df):,}"
    )

    print(
        f"So mon hoc: "
        f"{result_df['Subject'].nunique()}"
    )

    print(
        f"So nam: "
        f"{result_df['Year'].nunique()}"
    )

    print(
        f"So tinh khac nhau: "
        f"{result_df['Province'].nunique()}"
    )

    print(
        "\nDa tao xong CSV, Heatmap va TXT report."
    )


if __name__ == "__main__":
    main()