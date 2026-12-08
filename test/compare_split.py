# まとめて判定した出力（swallow_label.py）と、属性ごとに分けて判定した出力（swallow_label_split.py）を比べる
#   - 理由欄に解釈表現（示唆・読み取れ・ほのめか）が出る割合
#   - 隣り合う発話で理由が完全に一致する件数（前の発話の理由のコピー）
#   - ラベルの分布と、両方で自己開示有りになった発話でのラベル一致率
# 使い方: python test/compare_split.py <まとめて判定.json> <分けて判定.json> [属性キー ...]
import json
import re
import sys
from collections import Counter

HEDGE = re.compile(r"示唆|読み取れ|ほのめか")
DEFAULT_KEYS = ["Disruption_life", "psychological_resistance", "negative_aspects", "introspection"]


def load(path):
    with open(path, encoding="utf-8") as f:
        return {d["dialogue_id"]: d["labels"] for d in json.load(f)}


def stats(dialogues, key, ids):
    reasons, labels, copies, pairs = [], Counter(), 0, 0
    for did in ids:
        prev = None
        for t in dialogues[did]:
            r = t.get(f"{key}_reason")
            if r is None:
                prev = None
                continue
            reasons.append(r)
            labels[t[key]] += 1
            if prev is not None:
                pairs += 1
                copies += r == prev
            prev = r
    n = len(reasons)
    hedge = sum(bool(HEDGE.search(r)) for r in reasons)
    quote = sum("『" in r for r in reasons)
    none = sum(r.startswith("該当する語句なし") for r in reasons)
    return n, hedge, quote, none, copies, pairs, labels


def pct(a, b):
    return f"{a / b * 100:5.1f}% ({a}/{b})" if b else "  -"


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__ or "python test/compare_split.py <まとめて判定.json> <分けて判定.json> [属性キー ...]")
    a, b = load(sys.argv[1]), load(sys.argv[2])
    keys = sys.argv[3:] or DEFAULT_KEYS
    ids = sorted(set(a) & set(b))
    print(f"共通の対話: {len(ids)}件 ({ids[0]}〜{ids[-1]})" if ids else "共通の対話がありません")
    if not ids:
        return

    # gate の比較
    sd_a = sum(t["self_disclosure"] == "1" for i in ids for t in a[i])
    sd_b = sum(t["self_disclosure"] == "1" for i in ids for t in b[i])
    total = sum(len(a[i]) for i in ids)
    gate_agree = sum(
        x["self_disclosure"] == y["self_disclosure"] for i in ids for x, y in zip(a[i], b[i])
    )
    print(f"\n自己開示有り: まとめて {sd_a}/{total} ／ 分けて {sd_b}/{total} ／ gate一致 {pct(gate_agree, total)}")

    for key in keys:
        print(f"\n== {key} ==")
        for name, d in (("まとめて", a), ("分けて", b)):
            n, hedge, quote, none, copies, pairs, labels = stats(d, key, ids)
            dist = " ".join(f"{v}:{labels[v]}" for v in sorted(labels))
            print(f"[{name}] 判定数 {n}")
            print(f"  解釈表現(示唆/読み取れ/ほのめか) {pct(hedge, n)}")
            print(f"  『』引用あり {pct(quote, n)} ／ 「該当する語句なし」始まり {pct(none, n)}")
            print(f"  隣の発話と理由が完全一致 {pct(copies, pairs)}")
            print(f"  ラベル {dist}")
        both = [
            (x[key], y[key])
            for i in ids
            for x, y in zip(a[i], b[i])
            if key in x and key in y
        ]
        agree = sum(p == q for p, q in both)
        print(f"  両方で判定した発話のラベル一致 {pct(agree, len(both))}")
        print("  混同表（行=まとめて, 列=分けて）")
        vals = sorted({v for p in both for v in p})
        c = Counter(both)
        print("       " + " ".join(f"{v:>5}" for v in vals))
        for p in vals:
            print(f"  {p:>4} " + " ".join(f"{c[(p, q)]:>5}" for q in vals))


if __name__ == "__main__":
    main()
