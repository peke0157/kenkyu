# 正解ラベル (docs/exp/ESconvja_gold_sample150.json) と LLM の出力結果を突き合わせて評価するプログラム
# 使い方:
#   python test/eval_gold.py                      # 出力結果のファイルを一覧から選ぶ (複数選択可)
#   python test/eval_gold.py <JSON> [<JSON> ...]  # 出力結果のファイルを直接指定
#   評価のあと r でファイル選択に戻って別のファイルを評価できる。q で終了。
# 比較の対象:
#   - 正解・出力の両方にある発話 (dialogue_id, turn_num) のみ
#   - 各ラベルは正解・出力の両方に値がある発話のみ (正解が "" の発話や、出力で属性が付いていない発話は対象外)
# 出力: ラベルごとの一致数・一致率・混同行列・クラスごとの Precision/Recall/F1・macro F1
#   types で判定した出力 (swallow_label_split.py) は、種類から決めた値 (<キー>) に加えて
#   モデル自身の値 (<キー>_llm) も、同じ正解ラベルと比べる
# 保存: まとめを output_label_data/eval/summary.csv に追記、詳細を output_label_data/eval/<出力ファイル名>_<日時>.json に保存
#       食い違った発話の一覧を output_label_data/eval/<出力ファイル名>_<日時>_mismatches.json に保存
#       混同行列とクラスごとの Precision/Recall/F1 を output_label_data/eval/class_details.csv に追記
import csv
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GOLD_PATH = PROJECT_ROOT / "docs" / "exp" / "ESconvja_gold_sample150.json"
OUTPUT_DIRS = [PROJECT_ROOT / "output_label_data", PROJECT_ROOT / "output_label_data" / "test"]
# 結果の保存先: まとめは summary.csv に追記、詳細は実行ごとに JSON で保存
SAVE_DIR = PROJECT_ROOT / "output_label_data" / "eval"  # 直下や test/ に置くとファイル選択の一覧に混ざるので分ける
SUMMARY_CSV = SAVE_DIR / "summary.csv"
SUMMARY_HEADER = [
    "実行日時", "出力ファイル", "ラベル", "比較数", "一致数",
    "一致率", "F1(1)", "macroF1", "対象外(出力に値なし)", "詳細JSON",
]
# 混同行列とクラスごとの指標: 1行 = 1ラベルの1正解クラス (混同行列の1行と、そのクラスの P/R/F1)
CLASS_DETAILS_CSV = SAVE_DIR / "class_details.csv"
CLASS_VALUES = ["0", "1", "2"]
CLASS_DETAILS_HEADER = [
    "実行日時", "出力ファイル", "ラベル", "正解クラス", "正解数",
    *[f"出力{v}" for v in CLASS_VALUES], "Precision", "Recall", "F1", "詳細JSON",
]
# 理由のキー名が「ラベル名_reason」になっていないもの
REASON_KEYS = {"self_disclosure": "sd_reason"}
# ファイル選択で表示する件数 (更新日時の新しい順)
MAX_FILES = 20
LABEL_KEYS = [
    "self_disclosure",
    "Disruption_life",
    "psychological_resistance",
    "negative_aspects",
    "introspection",
]


def load(paths):
    """{(dialogue_id, turn_num): 発話dict} を返す。複数ファイルはまとめる"""
    turns = {}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for d in json.load(f):
                for t in d.get("labels", []):
                    turns[(d["dialogue_id"], t["turn_num"])] = t
    return turns


def choose_files():
    """出力結果のファイルを一覧から選ばせる (空白区切りで複数可, q なら None)"""
    files = sorted(
        (p for dir_ in OUTPUT_DIRS for p in dir_.glob("*.json") if p.stat().st_size > 0),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )[:MAX_FILES]
    if not files:
        sys.exit("output_label_data に評価できる JSON ファイルがありません")
    print("評価する出力結果を選んでください (空白区切りで複数可, Enter で一番新しいファイル, q で終了):")
    for i, p in enumerate(files, 1):
        print(f"  {i:>2}: {p.relative_to(PROJECT_ROOT)}")
    while True:
        s = input("番号: ").strip()
        if s.lower() in ("q", "quit", "exit"):
            return None
        if s.lower() == "r":
            print("ここが最初の画面なので戻れません")
            continue
        if s == "":
            return [files[0]]
        nums = s.replace(",", " ").split()
        if all(n.isdigit() and 1 <= int(n) <= len(files) for n in nums):
            return [files[int(n) - 1] for n in nums]
        print("正しい番号を入力してください")


def rel(path):
    """表示・記録用にプロジェクトからの相対パスにする (プロジェクト外ならそのまま)"""
    path = Path(path).resolve()
    return str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path)


def has_value(v):
    return v is not None and str(v).strip() != ""


def eval_targets(pred):
    """評価する (表示名, 正解のキー, 出力のキー) の一覧。
    出力に <キー>_llm があるラベルは、モデル自身の値も評価する"""
    pred_keys = {k for t in pred.values() for k in t}
    targets = []
    for key in LABEL_KEYS:
        targets.append((key, key, key))
        if f"{key}_llm" in pred_keys:
            targets.append((f"{key}_llm", key, f"{key}_llm"))
    return targets


def evaluate(gold, pred, key, pred_key=None):
    """両方に値がある発話で (正解, 予測) の組と、食い違った発話の一覧を集める。
    key は正解のキー、pred_key は出力のキー (省略時は key と同じ。モデル自身の値なら <key>_llm)"""
    pred_key = pred_key or key
    pairs, mismatches = [], []
    reason_key = REASON_KEYS.get(key, f"{key}_reason")
    for k in sorted(gold.keys() & pred.keys()):
        g, p = gold[k], pred[k]
        if not (has_value(g.get(key)) and has_value(p.get(pred_key))):
            continue
        gv, pv = str(g[key]).strip(), str(p[pred_key]).strip()
        pairs.append((gv, pv))
        if gv != pv:
            record = {
                "dialogue_id": k[0],
                "turn_num": k[1],
                "speaker": p.get("speaker"),
                "content": str(p.get("content", "")).strip(),
                "pattern": f"{gv}→{pv}",
                "gold": gv,
                "pred": pv,
                # ラベル別の理由が無い出力 (15018bd など) は共通の reason を使う
                "pred_reason": p.get(reason_key, p.get("reason")),
            }
            # split 系の出力にある補足キー (種類と、もう一方の値) があれば残す
            if f"{key}_type" in p:
                record["pred_type"] = p[f"{key}_type"]
            if pred_key == key and f"{key}_llm" in p:
                record["pred_llm"] = p[f"{key}_llm"]
            if pred_key != key and key in p:
                record["pred_from_type"] = p[key]
            # 属性の食い違いでは、自己開示の判定も並べておく
            if key != "self_disclosure":
                record["gold_self_disclosure"] = g.get("self_disclosure")
                record["pred_self_disclosure"] = p.get("self_disclosure")
            mismatches.append(record)
    # 正解には値があるが、出力に値がない発話 (出力が自己開示無しにした等) の件数
    gold_only = sum(
        1
        for k in gold.keys() & pred.keys()
        if has_value(gold[k].get(key)) and not has_value(pred[k].get(pred_key))
    )
    return pairs, gold_only, mismatches


def prf(pairs, cls):
    tp = sum(g == cls and p == cls for g, p in pairs)
    n_pred = sum(p == cls for _, p in pairs)
    n_gold = sum(g == cls for g, _ in pairs)
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_gold if n_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1, n_gold


def report(name, pairs, gold_only):
    """結果を表示し、保存用の詳細を dict で返す (比較できる発話がなければ None)"""
    note = " (モデル自身の値)" if name.endswith("_llm") else ""
    print(f"\n== {name}{note} ==")
    n = len(pairs)
    if n == 0:
        print("  比較できる発話がありません")
        return None
    agree = sum(g == p for g, p in pairs)
    print(f"  比較数 {n} ／ 一致数 {agree} ／ 一致率 {agree / n * 100:.1f}%")
    if gold_only:
        print(f"  (正解には値があるが出力に値がなく対象外: {gold_only} 件)")

    classes = sorted({v for pair in pairs for v in pair})
    c = Counter(pairs)
    print("  混同行列 (行=正解, 列=出力)")
    print("        " + "".join(f"{v:>6}" for v in classes))
    for g in classes:
        print(f"  {g:>5} " + "".join(f"{c[(g, p)]:>6}" for p in classes))

    print("  クラス  Precision  Recall     F1   正解数")
    per_class = {}
    for cls in classes:
        precision, recall, f1, n_gold = prf(pairs, cls)
        per_class[cls] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "gold_count": n_gold,
        }
        print(f"  {cls:>5}  {precision:9.3f} {recall:7.3f} {f1:6.3f} {n_gold:>8}")
    # 正解に1件もないクラスは macro F1 から除く
    gold_classes = {g for g, _ in pairs}
    macro = sum(per_class[cls]["f1"] for cls in gold_classes) / len(gold_classes)
    print(f"  macro F1: {macro:.3f}")
    return {
        "compared": n,
        "agree": agree,
        "accuracy": round(agree / n, 4),
        "f1_class1": per_class["1"]["f1"] if "1" in per_class else None,
        "macro_f1": round(macro, 4),
        "excluded_gold_only": gold_only,
        "classes": classes,
        # confusion_matrix[正解][出力] = 件数
        "confusion_matrix": {g: {p: c[(g, p)] for p in classes} for g in classes},
        "per_class": per_class,
    }


def save(paths, results, mismatches, common_ids, common_turns, run_at):
    """まとめを summary.csv に追記し、詳細と食い違った発話の一覧を JSON に保存する"""
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    output_names = "+".join(p.name for p in paths)
    base = f"{'+'.join(p.stem for p in paths)}_{run_at:%Y%m%d_%H%M%S}"

    # 食い違った発話: output_label_data/eval/<出力ファイル名>_<日時>_mismatches.json
    # ラベルごとに (正解→出力) のパターン別にまとめる
    mismatch_path = SAVE_DIR / f"{base}_mismatches.json"
    mismatch_data = {
        "run_at": run_at.isoformat(timespec="seconds"),
        "gold": rel(GOLD_PATH),
        "outputs": [rel(p) for p in paths],
        "labels": {
            key: {
                "count": len(records),
                "patterns": {
                    pattern: [r for r in records if r["pattern"] == pattern]
                    for pattern in sorted({r["pattern"] for r in records})
                },
            }
            for key, records in mismatches.items()
            if key in results
        },
    }
    with open(mismatch_path, "w", encoding="utf-8") as f:
        json.dump(mismatch_data, f, ensure_ascii=False, indent=2)

    # 詳細: output_label_data/eval/<出力ファイル名>_<日時>.json
    detail_path = SAVE_DIR / f"{base}.json"
    detail = {
        "run_at": run_at.isoformat(timespec="seconds"),
        "gold": rel(GOLD_PATH),
        "outputs": [rel(p) for p in paths],
        "common_dialogues": len(common_ids),
        "common_turns": common_turns,
        "labels": results,
        "mismatches_file": mismatch_path.name,
    }
    with open(detail_path, "w", encoding="utf-8") as f:
        json.dump(detail, f, ensure_ascii=False, indent=2)

    # まとめ: output_label_data/eval/summary.csv に1ラベル1行で追記 (新規作成時のみ BOM 付きでヘッダを書く)
    is_new = not SUMMARY_CSV.exists()
    with open(SUMMARY_CSV, "a", encoding="utf-8-sig" if is_new else "utf-8", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(SUMMARY_HEADER)
        for key, r in results.items():
            writer.writerow([
                run_at.strftime("%Y-%m-%d %H:%M:%S"),
                output_names,
                key,
                r["compared"],
                r["agree"],
                f"{r['accuracy']:.4f}",
                "" if r["f1_class1"] is None else f"{r['f1_class1']:.4f}",
                f"{r['macro_f1']:.4f}",
                r["excluded_gold_only"],
                detail_path.name,
            ])
    # 混同行列とクラスごとの指標: output_label_data/eval/class_details.csv に追記
    is_new = not CLASS_DETAILS_CSV.exists()
    with open(CLASS_DETAILS_CSV, "a", encoding="utf-8-sig" if is_new else "utf-8", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(CLASS_DETAILS_HEADER)
        for key, r in results.items():
            others = [v for v in r["classes"] if v not in CLASS_VALUES]
            if others:
                print(f"注意: {key} に 0/1/2 以外の値 {others} があり、class_details.csv には入りません")
            for cls in r["classes"]:
                if cls in others:
                    continue
                m = r["per_class"][cls]
                writer.writerow([
                    run_at.strftime("%Y-%m-%d %H:%M:%S"),
                    output_names,
                    key,
                    cls,
                    m["gold_count"],
                    *[r["confusion_matrix"][cls].get(v, 0) for v in CLASS_VALUES],
                    f"{m['precision']:.4f}",
                    f"{m['recall']:.4f}",
                    f"{m['f1']:.4f}",
                    detail_path.name,
                ])

    print(f"\n保存しました: {rel(SUMMARY_CSV)}・{rel(CLASS_DETAILS_CSV)} (追記), {rel(detail_path)}")
    counts = ", ".join(f"{key} {len(mismatches[key])}件" for key in results)
    print(f"食い違った発話 ({counts}): {rel(mismatch_path)}")


def run(paths):
    """選んだ出力結果を評価して表示・保存する"""
    gold = load([GOLD_PATH])
    pred = load(paths)
    common = gold.keys() & pred.keys()
    gold_ids = {d for d, _ in gold}
    pred_ids = {d for d, _ in pred}
    common_ids = gold_ids & pred_ids
    print(f"\n正解: {GOLD_PATH.relative_to(PROJECT_ROOT)} ({len(gold_ids)} 対話)")
    print("出力: " + ", ".join(p.name for p in paths) + f" ({len(pred_ids)} 対話)")
    print(f"共通: {len(common_ids)} 対話 ／ {len(common)} 発話")
    if not common:
        return
    missing = {k for k in gold if k[0] in common_ids} - pred.keys()
    if missing:
        print(f"  (共通の対話のうち出力に無い発話: {len(missing)} 件)")

    run_at = datetime.now()
    results, mismatches = {}, {}
    for name, key, pred_key in eval_targets(pred):
        pairs, gold_only, mismatches[name] = evaluate(gold, pred, key, pred_key)
        result = report(name, pairs, gold_only)
        if result:
            results[name] = result

    print("\n== まとめ ==  (_llm はモデル自身の値)")
    print(f"  {'ラベル':<30}{'比較数':>6}{'一致数':>6}{'一致率':>8}{'F1(1)':>8}{'macroF1':>9}")
    for name, r in results.items():
        f1_str = f"{r['f1_class1']:.3f}" if r["f1_class1"] is not None else "-"
        print(
            f"  {name:<33}{r['compared']:>6}{r['agree']:>7}"
            f"{r['accuracy'] * 100:>8.1f}%{f1_str:>8}{r['macro_f1']:>9.3f}"
        )

    if results:
        save(paths, results, mismatches, common_ids, len(common), run_at)


def ask_back():
    """評価のあと、r ならファイル選択に戻る (True)、q なら終了 (False)"""
    while True:
        s = input("\nr でファイル選択に戻る, q で終了: ").strip().lower()
        if s in ("q", "quit", "exit"):
            return False
        if s == "r":
            print()
            return True
        print("r か q を入力してください")


def main():
    paths = [Path(a) for a in sys.argv[1:]] or choose_files()
    while paths:
        run(paths)
        if not ask_back():
            break
        paths = choose_files()


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print()
