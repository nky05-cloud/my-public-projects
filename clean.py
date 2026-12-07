import csv
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "raw" / "따릉이_B.csv"
OUTPUT = ROOT / "data" / "clean.csv"
FEATURES = ("요일", "대여소유형", "거치대수", "기온", "강수량", "풍속")
TARGET = "대여수준"
WEEKDAYS = "월화수목금토일"


def main():
    if not INPUT.is_file():
        raise SystemExit("원본 파일을 raw/따릉이_B.csv에 넣어 주세요.")
    with INPUT.open(encoding="utf-8-sig", newline="") as source:
        rows = [tuple(row.items()) for row in csv.DictReader(source)]

    unique_rows = [dict(row) for row in dict.fromkeys(rows)]
    cleaned = []
    for row in unique_rows:
        record = {column: row[column] for column in (*FEATURES, TARGET)}
        record["요일"] = WEEKDAYS[date.fromisoformat(row["날짜"]).weekday()]
        record["거치대수"] = abs(int(row["거치대수"]))
        temperature = float(row["기온"].removesuffix("도"))
        record["기온"] = "" if temperature == -99 else temperature
        cleaned.append(record)

    OUTPUT.parent.mkdir(exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=[*FEATURES, TARGET])
        writer.writeheader()
        writer.writerows(cleaned)

    print(f"원본 {len(rows)}행 / 중복 제거 {len(rows) - len(cleaned)}행 / 정제 {len(cleaned)}행")
    for column in ("기온", "강수량"):
        missing = sum(row[column] == "" for row in cleaned)
        print(f"{column} 결측 {missing}행")


if __name__ == "__main__":
    main()
