# 出力ファイルの保存先を決めるモジュール
# 既存のファイルを上書きしないように、<prefix>_1.json, <prefix>_2.json ... と番号を増やして新しいファイルを作る
import re
from pathlib import Path


def next_output_path(out_dir, prefix):
    """out_dir 内の <prefix>_<番号>.json のうち一番大きい番号 + 1 のファイルを作って返す。
    同時に2つ実行しても同じ番号にならないよう、ここで空のファイルを作って番号を確保する。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)\.json$")
    numbers = [int(m.group(1)) for p in out_dir.iterdir() if (m := pattern.match(p.name))]
    n = max(numbers, default=0) + 1
    while True:
        path = out_dir / f"{prefix}_{n}.json"
        try:
            path.open("x").close()
            return path
        except FileExistsError:
            n += 1
