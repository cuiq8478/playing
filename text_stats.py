import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="统计 UTF-8 文本文件的行数、词数和字符数")
    parser.add_argument("file", type=Path, help="要统计的文件路径")
    args = parser.parse_args()
    lines = words = characters = 0
    try:
        with args.file.open(encoding="utf-8", newline="") as source:
            for line in source:
                lines += 1
                words += len(line.split())
                characters += len(line)
    except (OSError, UnicodeError) as error:
        parser.error(str(error))
    print(f"行数：{lines}，词数：{words}，字符数：{characters}")


if __name__ == "__main__":
    main()
