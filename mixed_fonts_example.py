"""Generate a single cloud using separate fonts for English, Chinese, and Japanese."""

import argparse

from truewordcloud import TrueWordCloud


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("english_font", help="Path to the default English font")
    parser.add_argument("chinese_font", help="Path to a Simplified Chinese font")
    parser.add_argument("japanese_font", help="Path to a Japanese font or font collection")
    parser.add_argument("--japanese-face", type=int, default=0, help="Zero-based face index")
    parser.add_argument("--output", default="mixed_fonts.png", help="Output PNG path")
    args = parser.parse_args()

    english = {"garden": 100, "flowers": 52, "nature": 44}
    chinese = {"花园": 88, "种子": 58, "蝴蝶": 43}
    japanese = {"ひまわり": 82, "花びら": 54, "木漏れ日": 42}
    fonts_by_word = {word: args.chinese_font for word in chinese}
    fonts_by_word.update(
        {word: (args.japanese_font, args.japanese_face) for word in japanese}
    )

    cloud = TrueWordCloud(
        values={**english, **chinese, **japanese},
        font_path=args.english_font,
        fonts_by_word=fonts_by_word,
        method="greedy",
        base_font_size=92,
        margin=9,
        seed=42,
    )
    cloud.generate().save(args.output)
    if len(cloud.words) != len(english) + len(chinese) + len(japanese):
        raise RuntimeError("The layout could not place every example word.")


if __name__ == "__main__":
    main()
