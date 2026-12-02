
from pathlib import Path
from collections import defaultdict
from itertools import combinations
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import log_ndtr


# ==============================
# 1. CONFIGURATION
# ==============================

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data" / "cleaned"
OUTPUT_DIR = ROOT_DIR / "outputs" / "reports"

YEARS = list(range(2018, 2026))
CHUNK_SIZE = 500_000
ALPHA = 0.05

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==============================
# 2. LOAD AND COUNT DATA
# ==============================

def load_score_frequencies():

    score_counts = defaultdict(int)
    year_counts = defaultdict(int)
    invalid_counts = defaultdict(int)

    print("=" * 65)
    print("DUNN POST-HOC TEST - MATHEMATICS")
    print("=" * 65)

    for year in YEARS:

        file_path = DATA_DIR / f"cleaned_{year}.csv"

        if not file_path.exists():
            raise FileNotFoundError(
                f"Khong tim thay file: {file_path}"
            )

        print(f"\nDang doc du lieu nam {year}...")

        for chunk in pd.read_csv(
            file_path,
            usecols=["toan"],
            chunksize=CHUNK_SIZE
        ):

            scores = pd.to_numeric(
                chunk["toan"],
                errors="coerce"
            )

            valid_mask = (
                scores.notna()
                & scores.between(0, 10)
            )

            valid_scores = scores[valid_mask]

            invalid_counts[year] += (
                len(chunk) - len(valid_scores)
            )

            frequencies = valid_scores.value_counts(
                sort=False
            )

            for score, count in frequencies.items():

                score_counts[float(score)] += int(count)

                year_counts[year] += int(count)

        print(
            f"Nam {year}: "
            f"{year_counts[year]:,} diem hop le"
        )

        print(
            f"Du lieu khong hop le: "
            f"{invalid_counts[year]:,}"
        )

    if not score_counts:
        raise ValueError("Khong co du lieu diem hop le.")

    return score_counts, year_counts, invalid_counts


# ==============================
# 3. CALCULATE POOLED RANKS
# ==============================

def calculate_rank_statistics(
    score_counts,
    year_counts
):

    scores = np.array(
        sorted(score_counts.keys()),
        dtype=np.float64
    )

    frequencies = np.array(
        [score_counts[s] for s in scores],
        dtype=np.float64
    )

    total_n = int(frequencies.sum())

    cumulative_before = np.cumsum(frequencies) - frequencies

    average_ranks = (
        cumulative_before + (frequencies + 1) / 2
    )

    rank_lookup = dict(
        zip(scores, average_ranks)
    )

    rank_sums = {
        year: 0.0
        for year in YEARS
    }

    for year in YEARS:

        file_path = DATA_DIR / f"cleaned_{year}.csv"

        for chunk in pd.read_csv(
            file_path,
            usecols=["toan"],
            chunksize=CHUNK_SIZE
        ):

            values = pd.to_numeric(
                chunk["toan"],
                errors="coerce"
            )

            values = values[
                values.notna()
                & values.between(0, 10)
            ]

            if len(values) == 0:
                continue

            frequencies_by_score = values.value_counts(
                sort=False
            )

            for score, count in frequencies_by_score.items():

                rank_sums[year] += (
                    rank_lookup[float(score)] * int(count)
                )

    tie_sum = np.sum(
        frequencies ** 3 - frequencies
    )

    tie_correction = (
        1 - tie_sum / (total_n ** 3 - total_n)
        if total_n > 1 else 0
    )

    if tie_correction <= 0:
        raise ValueError(
            "Khong the tinh Dunn Test: tie correction <= 0."
        )

    return (
        total_n,
        rank_sums,
        tie_correction
    )


# ==============================
# 4. CALCULATE DUNN TEST
# ==============================

def calculate_dunn_test(
    year_counts,
    rank_sums,
    total_n,
    tie_correction
):

    results = []

    variance_factor = (
        total_n * (total_n + 1) / 12
    ) * tie_correction

    for year_a, year_b in combinations(YEARS, 2):

        n_a = year_counts[year_a]
        n_b = year_counts[year_b]

        mean_rank_a = rank_sums[year_a] / n_a
        mean_rank_b = rank_sums[year_b] / n_b

        standard_error = math.sqrt(
            variance_factor * (
                1 / n_a + 1 / n_b
            )
        )

        z_statistic = (
            mean_rank_a - mean_rank_b
        ) / standard_error

        log_p_value = min(
            0.0,
            math.log(2) + float(
                log_ndtr(-abs(z_statistic))
            )
        )

        results.append({
            "Year_A": year_a,
            "Year_B": year_b,
            "N_A": n_a,
            "N_B": n_b,
            "Mean_Rank_A": mean_rank_a,
            "Mean_Rank_B": mean_rank_b,
            "Z_Statistic": z_statistic,
            "Log_P_Value": log_p_value
        })

    return results


# ==============================
# 5. HOLM CORRECTION
# ==============================

def apply_holm_correction(results):

    sorted_results = sorted(
        results,
        key=lambda x: x["Log_P_Value"]
    )

    total_tests = len(sorted_results)

    previous_log_adjusted = -math.inf

    for index, result in enumerate(sorted_results):

        multiplier = total_tests - index

        candidate = (
            result["Log_P_Value"]
            + math.log(multiplier)
        )

        adjusted_log_p = min(
            0.0,
            max(previous_log_adjusted, candidate)
        )

        previous_log_adjusted = adjusted_log_p

        result["Log_P_Holm"] = adjusted_log_p

        result["P_Value"] = math.exp(
            result["Log_P_Value"]
        )

        result["P_Value_Log10"] = (
            result["Log_P_Value"] / math.log(10)
        )

        result["P_Adjusted"] = math.exp(
            adjusted_log_p
        )

        result["P_Adjusted_Log10"] = (
            adjusted_log_p / math.log(10)
        )

        result["Significant"] = (
            adjusted_log_p < math.log(ALPHA)
        )

    return results


# ==============================
# 6. SAVE CSV REPORT
# ==============================

def save_csv_report(results):

    df = pd.DataFrame(results)

    df = df.drop(
        columns=["Log_P_Value", "Log_P_Holm"]
    )

    df = df.sort_values(
        "P_Adjusted_Log10",
        ascending=True
    )

    output_file = (
        OUTPUT_DIR / "dunn_toan_results.csv"
    )

    df.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nDa luu CSV: {output_file}")

    return df


# ==============================
# 7. CREATE HEATMAP
# ==============================

def create_heatmap(results):

    matrix = np.full(
        (len(YEARS), len(YEARS)),
        np.nan
    )

    year_index = {
        year: index
        for index, year in enumerate(YEARS)
    }

    for result in results:

        i = year_index[result["Year_A"]]
        j = year_index[result["Year_B"]]

        log10_p = result["P_Adjusted_Log10"]

        strength = min(
            50,
            max(0, -log10_p)
        )

        matrix[i, j] = strength
        matrix[j, i] = strength

    fig, ax = plt.subplots(
        figsize=(11, 9)
    )

    image = ax.imshow(
        matrix,
        cmap="YlOrRd",
        vmin=0,
        vmax=50
    )

    ax.set_xticks(range(len(YEARS)))
    ax.set_yticks(range(len(YEARS)))

    ax.set_xticklabels(YEARS)
    ax.set_yticklabels(YEARS)

    ax.set_xlabel("Nam thi")
    ax.set_ylabel("Nam thi")

    ax.set_title(
        "Dunn Post-hoc Test - Mathematics\n"
        "Holm-adjusted P-values"
    )

    for i in range(len(YEARS)):

        for j in range(len(YEARS)):

            if i == j:
                ax.text(
                    j, i, "-",
                    ha="center",
                    va="center"
                )

            elif not np.isnan(matrix[i, j]):

                ax.text(
                    j,
                    i,
                    f"{matrix[i, j]:.1f}",
                    ha="center",
                    va="center",
                    fontsize=8
                )

    colorbar = fig.colorbar(
        image,
        ax=ax
    )

    colorbar.set_label(
        "-log10(Holm-adjusted P-value), capped at 50"
    )

    plt.tight_layout()

    output_file = (
        OUTPUT_DIR / "dunn_toan_heatmap.png"
    )

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Da luu Heatmap: {output_file}")


# ==============================
# 8. CREATE TEXT REPORT
# ==============================

def format_p_value(log10_p):

    if log10_p < -300:
        return f"< 1e-300 (log10={log10_p:.2f})"

    return f"{10 ** log10_p:.6e}"


def save_text_report(
    results,
    year_counts,
    invalid_counts,
    total_n,
    tie_correction
):

    output_file = (
        OUTPUT_DIR / "dunn_toan_report.txt"
    )

    significant_results = [
        result for result in results
        if result["Significant"]
    ]

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "DUNN POST-HOC TEST - MON TOAN\n"
        )

        f.write("=" * 65 + "\n\n")

        f.write(
            f"Tong so thi sinh hop le: {total_n:,}\n"
        )

        f.write(
            f"So cap so sanh: {len(results)}\n"
        )

        f.write(
            f"Tie correction: {tie_correction:.10f}\n"
        )

        f.write(
            f"Muc y nghia alpha: {ALPHA}\n"
        )

        f.write(
            "Phuong phap hieu chinh: Holm\n\n"
        )

        f.write("SO LUONG DU LIEU THEO NAM\n")
        f.write("-" * 65 + "\n")

        for year in YEARS:

            f.write(
                f"{year}: "
                f"{year_counts[year]:,} hop le | "
                f"{invalid_counts[year]:,} khong hop le\n"
            )

        f.write("\nKET QUA DUNN POST-HOC\n")
        f.write("=" * 65 + "\n")

        for result in sorted(
            results,
            key=lambda x: (
                x["Year_A"],
                x["Year_B"]
            )
        ):

            f.write(
                f"\n{result['Year_A']} vs "
                f"{result['Year_B']}\n"
            )

            f.write(
                f"  Z statistic: "
                f"{result['Z_Statistic']:.6f}\n"
            )

            f.write(
                f"  P-value: "
                f"{format_p_value(result['P_Value_Log10'])}\n"
            )

            f.write(
                f"  Holm-adjusted P-value: "
                f"{format_p_value(result['P_Adjusted_Log10'])}\n"
            )

            f.write(
                f"  Significant: "
                f"{result['Significant']}\n"
            )

        f.write("\n")
        f.write("=" * 65 + "\n")

        f.write(
            "TONG KET\n"
        )

        f.write(
            f"So cap co y nghia thong ke: "
            f"{len(significant_results)}/{len(results)}\n"
        )

        f.write(
            f"So cap khong co y nghia thong ke: "
            f"{len(results) - len(significant_results)}/{len(results)}\n"
        )

        f.write(
            "\nKet luan: Cac cap nam co Holm-adjusted "
            "P-value < 0.05 co su khac biet "
            "co y nghia thong ke ve phan phoi diem Toan.\n"
        )

    print(f"Da luu TXT: {output_file}")


# ==============================
# 9. MAIN
# ==============================

def main():

    score_counts, year_counts, invalid_counts = (
        load_score_frequencies()
    )

    total_n, rank_sums, tie_correction = (
        calculate_rank_statistics(
            score_counts,
            year_counts
        )
    )

    print("\nDang thuc hien Dunn Post-hoc Test...")

    results = calculate_dunn_test(
        year_counts,
        rank_sums,
        total_n,
        tie_correction
    )

    results = apply_holm_correction(results)

    df = save_csv_report(results)

    create_heatmap(results)

    save_text_report(
        results,
        year_counts,
        invalid_counts,
        total_n,
        tie_correction
    )

    print("\n" + "=" * 65)
    print("HOAN THANH DUNN POST-HOC TEST")
    print("=" * 65)

    print(
        f"Tong thi sinh hop le: {total_n:,}"
    )

    print(
        f"So cap so sanh: {len(results)}"
    )

    print(
        f"So cap co y nghia thong ke: "
        f"{sum(r['Significant'] for r in results)}"
    )

    print("\n5 cap co P-value hieu chinh nho nhat:")

    print(
        df[
            [
                "Year_A",
                "Year_B",
                "Z_Statistic",
                "P_Adjusted",
                "P_Adjusted_Log10",
                "Significant"
            ]
        ].head(5).to_string(index=False)
    )


if __name__ == "__main__":
    main()
