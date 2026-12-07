import argparse
import ast
import csv
import os
import re
from pathlib import Path

from clean import ROOT


PLACEHOLDER = re.compile(r"\[(?:입력|출력|작성|TODO)\]|\bTODO\b|_{3,}")
PRIVATE_FIELD = re.compile(r"이름|학번|연락처|주소")
PRIVATE_VALUE = re.compile(r"(?<!\d)01[016789][- .]?\d{3,4}[- .]?\d{4}(?!\d)|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
SECRET = re.compile(r"""\b\w*api_key\s*=\s*["'][^"'\n]+["']""", re.IGNORECASE)
EXCLUDED = {"raw", ".venv", "venv", ".git", "__pycache__"}


def text_files():
    for directory, subdirs, names in os.walk(ROOT):
        subdirs[:] = sorted(set(subdirs) - EXCLUDED)
        for name in sorted(names):
            path = Path(directory) / name
            if path.suffix.lower() in {".py", ".md", ".txt", ".toml", ".yaml", ".yml", ".json"}:
                yield path


def valid_python(path):
    try:
        ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        return True
    except (SyntaxError, OSError, UnicodeError):
        return False


def read_if_present(path):
    return path.read_text(encoding="utf-8-sig") if path.is_file() else ""


def inspect_data(path):
    if not path.is_file():
        return False, False
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        header = next(reader, [])
        rows = list(reader)
    safe = bool(header) and not any(PRIVATE_FIELD.search(field) for field in header)
    safe = safe and not any(PRIVATE_VALUE.search(value) for row in rows for value in row)
    return len(rows) >= 100, safe


def check():
    readme = read_if_present(ROOT / "README.md")
    ai_log = read_if_present(ROOT / "AI_LOG.md")
    clean_data = ROOT / "data" / "clean.csv"
    enough_rows, private_data_safe = inspect_data(clean_data)
    files = list(text_files())
    log = ROOT / "results" / "train_log.txt"
    inputs = [ROOT / "train.py", ROOT / "clean.py", clean_data]
    fresh = log.is_file() and all(
        path.is_file() and log.stat().st_mtime_ns > path.stat().st_mtime_ns
        for path in inputs
    )
    return [
        ("README", "넣으면" in readme and not PLACEHOLDER.search(readme)),
        ("데이터", enough_rows),
        ("코드 문법", all(valid_python(path) for path in files if path.suffix == ".py")),
        ("실행 증거", fresh),
        ("틀린 사례", (ROOT / "results" / "wrong_examples.csv").is_file()),
        ("비밀키", not any(SECRET.search(read_if_present(path)) for path in files)),
        ("개인정보", private_data_safe),
        ("AI 기록", bool(ai_log.strip()) and not PLACEHOLDER.search(ai_log)),
    ]


def main():
    parser = argparse.ArgumentParser(description="기말 프로젝트 제출 전 점검")
    parser.add_argument("output", nargs="?", type=Path)
    args = parser.parse_args()
    results = check()
    failures = sum(not passed for _, passed in results)
    lines = [f"{'PASS' if passed else 'FAIL'} {name}" for name, passed in results]
    output = "\n".join([*lines, f"FAIL {failures}개"]) + "\n"
    print(output, end="")
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
