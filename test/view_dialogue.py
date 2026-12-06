# swallow_label_output_*.json の中身を dialogue_id ごとに表示するプログラム
# 使い方:
#   python test/view_dialogue.py                 # ファイルを一覧から選ぶ
#   python test/view_dialogue.py <JSONファイル>   # ファイルを直接指定
# dialogue_id を入力するとその対話の中身を表示する。q で終了。
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "output_label_data"
# 理由のキー名が「ラベル名_reason」になっていないもの
REASON_KEYS = {"self_disclosure": "sd_reason"}


def choose_file():
    """output_label_data 内の空でない swallow_label*.json から1つ選ばせる"""
    files = sorted(
        (p for p in DATA_DIR.glob("swallow_label*.json") if p.stat().st_size > 0),
        key=lambda p: p.stat().st_mtime,
    )
    if not files:
        sys.exit(f"{DATA_DIR} に表示できる JSON ファイルがありません")
    print("ファイルを選んでください (Enter で一番新しいファイル):")
    for i, p in enumerate(files, 1):
        print(f"  {i}: {p.name}")
    while True:
        s = input("番号: ").strip()
        if s == "":
            return files[-1]
        if s.isdigit() and 1 <= int(s) <= len(files):
            return files[int(s) - 1]
        print("正しい番号を入力してください")


def show_dialogue(dialogue):
    print("=" * 70)
    print(f"dialogue_id: {dialogue['dialogue_id']}")
    print("=" * 70)
    for turn in dialogue.get("labels", []):
        print(f"\n[turn {turn.get('turn_num')}] {turn.get('speaker')}")
        print(f"  発話: {str(turn.get('content', '')).strip()}")
        # ラベル (xxx) とその理由 (xxx_reason) を並べて表示する
        # self_disclosure の理由だけはキー名が sd_reason になっている
        for key, value in turn.items():
            if key in ("turn_num", "speaker", "content") or key.endswith("_reason"):
                continue
            reason_key = REASON_KEYS.get(key, f"{key}_reason")
            reason = turn.get(reason_key)
            print(f"  - {key}: {value}" + (f"  ({reason})" if reason else ""))
    print()


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else choose_file()
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    dialogues = {d["dialogue_id"]: d for d in data}
    ids = sorted(dialogues)
    print(f"\n{path.name}: {len(ids)} 件 (dialogue_id {ids[0]} 〜 {ids[-1]})")

    while True:
        s = input("dialogue_id を入力して下さい (q で終了): ").strip()
        if s.lower() in ("q", "quit", "exit"):
            break
        if not s.isdigit():
            print("数字を入力してください")
            continue
        dialogue = dialogues.get(int(s))
        if dialogue is None:
            print(f"dialogue_id: {s} はこのファイルにありません")
            continue
        show_dialogue(dialogue)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print()
