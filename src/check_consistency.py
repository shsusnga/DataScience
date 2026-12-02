from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "cleaned"
REPORT_DIR = ROOT_DIR / "outputs" / "reports"

YEARS = list(range(2018, 2026))

SUBJECTS = [
    "toan", "ngu_van", "ngoai_ngu", "vat_li", "hoa_hoc",
    "sinh_hoc", "lich_su", "dia_li", "gdcd"
]

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    general, counts, out_of_range, means = {}, {}, {}, {}

    for year in YEARS:

        df = pd.read_csv(
            DATA_DIR / f"cleaned_{year}.csv",
            usecols=["sbd", "tinh"] + SUBJECTS
        )

        general[year] = {
            "Tong_thi_sinh": len(df),
            "SBD_trung": int(df["sbd"].duplicated().sum()),
            "Thieu_tinh": int(df["tinh"].isna().sum()),
            "So_tinh": int(df["tinh"].nunique()),
        }

        counts[year], out_of_range[year], means[year] = {}, {}, {}

        for subject in SUBJECTS:

            x = pd.to_numeric(df[subject], errors="coerce")
            valid = x[x.between(0, 10)]

            counts[year][subject] = int(valid.count())
            out_of_range[year][subject] = int(
                (x.notna() & ~x.between(0, 10)).sum()
            )
            means[year][subject] = (
                round(valid.mean(), 3) if len(valid) else None
            )

        print(f"Da kiem tra nam {year}")

    tables = {
        "1. TONG QUAN THEO NAM": pd.DataFrame(general).T,
        "2. SO THI SINH CO DIEM (hang: nam, cot: mon)": pd.DataFrame(counts).T,
        "3. SO DIEM NGOAI THANG 0-10": pd.DataFrame(out_of_range).T,
        "4. DIEM TRUNG BINH TUNG MON": pd.DataFrame(means).T,
    }

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)

    report_path = REPORT_DIR / "consistency_report.txt"

    with open(report_path, "w", encoding="utf-8") as f:
        for title, table in tables.items():
            block = f"\n{title}\n{'-' * 70}\n{table.to_string()}\n"
            print(block)
            f.write(block)

    print(f"\nDa luu: {report_path}")


if __name__ == "__main__":
    main()