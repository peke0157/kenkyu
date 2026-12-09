# ESconvのコーパスを OpenAI API でラベル付けするプログラム（Swallow の弱点を調べるための比較用）
# プロンプト（prompts/self-disclosure.md）・definitions.yaml・チャンク分割・直前の発話（context）の渡し方・
# 保存形式は swallow_label.py と同じにしてある。違うのはモデルと、出力をJSONに縛る方法だけ。
#   swallow_label.py: xgrammar（JSONスキーマ）
#   このプログラム:   OpenAI の Structured Outputs（JSONスキーマ, strict）
# 出力は swallow_label.py と同じ形式なので、test/view_dialogue.py <ファイル> や
# test/compare_split.py <Swallowの出力> <このプログラムの出力> でそのまま比べられる。
import argparse
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from prompt_builder import build_instructions, load_definition
from output_path import next_output_path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser()
parser.add_argument(
    "--corpus",
    type=Path,
    default=PROJECT_ROOT / "corpus" / "esconv-ja" / "ESconvja.json",
)
# 判定する対話の範囲（コーパスの添字。data[start:end] を処理する）
parser.add_argument("--start", type=int, default=1001)
parser.add_argument("--end", type=int, default=1010)
args = parser.parse_args()
CORPUS_PATH = args.corpus.expanduser().resolve()

DEF_PATH = PROJECT_ROOT / "definitions.yaml"
PROMPT_PATH = PROJECT_ROOT / "prompts/self-disclosure.md"

OPENAI_MODEL = os.getenv("OPENAI_LABEL_MODEL", "gpt-6-luna")
# 1回のAPI呼び出しで判定する発話数（swallow_label.py と同じ既定値）
CHUNK_SIZE = int(os.getenv("LLAMA_CHUNK_SIZE", "6"))
# 各塊の先頭の発話の前に、参照用として渡す直前の発話の最大数（swallow_label.py と同じ）
CONTEXT_MAX = int(os.getenv("LLAMA_CONTEXT_MAX", "6"))
# 出力の形式が合わなかったときにやり直す回数
MAX_ATTEMPTS = int(os.getenv("OPENAI_MAX_ATTEMPTS", "3"))

if CHUNK_SIZE < 1:
    raise ValueError("LLAMA_CHUNK_SIZEは1以上にしてください。")
if CONTEXT_MAX < 0:
    raise ValueError("LLAMA_CONTEXT_MAXは0以上にしてください。")

# APIキーは環境変数 OPENAI_API_KEY か、リポジトリ直下の .env から読む
load_dotenv(PROJECT_ROOT / ".env")
if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError(
        "OPENAI_API_KEY が設定されていません（環境変数かリポジトリ直下の .env に書いてください）。"
    )

with CORPUS_PATH.open("r", encoding="utf-8") as f:
    data = json.load(f)

definitions = load_definition(DEF_PATH)
instructions = build_instructions(PROMPT_PATH.read_text(encoding="utf-8"), definitions)

client = OpenAI(max_retries=5)  # 接続エラーやレート制限は SDK が自動でやり直す
SAVE_PATH = next_output_path(PROJECT_ROOT / "output_label_data", "openai_label_output")

# 全体の使用量（最後に表示する）
usage_total = {"calls": 0, "sec": 0.0, "input_tokens": 0, "output_tokens": 0}


def make_response_schema(turn_nums, defs):
    """swallow_label.py と同じ項目・同じ順番のスキーマ（Structured Outputs の strict に合わせた形）
    strict では、ルートが object であること、prefixItems・const が使えないことが swallow_label.py と違う。
    そのため {"labels": [...]} で包み、turn_num は塊の番号の enum にし、件数と順番は受け取った後に確認する。"""

    def enum_of(values):
        return {"type": "string", "enum": [str(v) for v in values]}

    def obj(properties):
        return {
            "type": "object",
            "properties": properties,
            "required": list(properties.keys()),
            "additionalProperties": False,
        }

    head = {
        "turn_num": {"type": "integer", "enum": list(turn_nums)},
        "sd_reason": {"type": "string"},
    }
    no_disclosure = obj({**head, "self_disclosure": enum_of(["0"])})

    with_attrs = {**head, "self_disclosure": enum_of(["1"])}
    for item in defs["attributes"]:
        # 各属性も「理由 → 値」の順で出力させる
        with_attrs[f"{item['key']}_reason"] = {"type": "string"}
        with_attrs[item["key"]] = enum_of(item["values"].keys())

    return obj(
        {
            "labels": {
                "type": "array",
                "items": {"anyOf": [no_disclosure, obj(with_attrs)]},
            }
        }
    )


def to_input(item):
    return {
        "turn_num": item["turn_num"],
        "speaker": item["speaker"],
        "content": item["content"],
    }


def judge_self_disclosure(text, context=()):
    """text: 判定する発話のリスト、context: その直前の発話（参照用で、ラベルは付けない）"""
    input_json = json.dumps(
        {
            "context": [to_input(x) for x in context],
            "targets": [to_input(x) for x in text],
        },
        ensure_ascii=False,
    )
    print({"role": "user", "content": input_json})

    expected = [x["turn_num"] for x in text]
    schema = make_response_schema(expected, definitions)

    for attempt in range(1, MAX_ATTEMPTS + 1):
        start = time.perf_counter()
        response = client.responses.create(
            model=OPENAI_MODEL,
            instructions=instructions,
            input=input_json,
            text={
                "format": {
                    "type": "json_schema",
                    "name": "self_disclosure_labels",
                    "schema": schema,
                    "strict": True,
                }
            },
        )
        sec = time.perf_counter() - start

        usage_total["calls"] += 1
        usage_total["sec"] += sec
        if response.usage:
            usage_total["input_tokens"] += response.usage.input_tokens
            usage_total["output_tokens"] += response.usage.output_tokens
            print(
                f"{sec: .2f}s(入力: {response.usage.input_tokens} tokens, "
                f"出力: {response.usage.output_tokens} tokens)"
            )

        result = response.output_text
        print("モデルの生出力:", repr(result))

        # 件数・順番・空の理由を確認する（strict では件数と順番をスキーマで固定できないため）
        problem = None
        try:
            result_list = json.loads(result)["labels"]
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            problem = f"JSONとして読めませんでした: {e}"
        else:
            got = [r["turn_num"] for r in result_list]
            if got != expected:
                problem = (
                    f"turn_numが入力と一致しません（入力 {expected} / 出力 {got}）"
                )
            elif any(
                not str(v).strip()
                for r in result_list
                for k, v in r.items()
                if k.endswith("_reason")
            ):
                problem = "空の理由があります"
        if problem is None:
            break
        print(f"警告: {problem}（{attempt}/{MAX_ATTEMPTS}回目）")
    else:
        raise RuntimeError(
            f"{MAX_ATTEMPTS}回試しても正しい形式の出力が得られませんでした: {problem}"
        )

    # モデルの判定結果に、元の発話（speaker・content）を付け足す（swallow_label.py と同じ形）
    return [
        {
            "turn_num": src["turn_num"],
            "speaker": src["speaker"],
            "content": src["content"],
            **{k: v for k, v in label.items() if k != "turn_num"},
        }
        for src, label in zip(text, result_list)
    ]


# dialog[i] の直前から、seeker と supporter の両方の発話が入るまでさかのぼる（swallow_label.py と同じ）
def context_before(dialog, i, max_turns=CONTEXT_MAX):
    ctx, seen = [], set()
    for j in range(i - 1, max(-1, i - 1 - max_turns), -1):
        ctx.insert(0, dialog[j])
        seen.add(dialog[j]["speaker"])
        if len(seen) == 2:
            break
    return ctx


# 対話を CHUNK_SIZE 発話ずつに分けて判定する（swallow_label.py と同じ）
def label_dataset(dialog):
    label_list = []
    for i in range(0, len(dialog), CHUNK_SIZE):
        label_list.extend(
            judge_self_disclosure(dialog[i : i + CHUNK_SIZE], context_before(dialog, i))
        )
    return label_list


def main():
    print(f"モデル: {OPENAI_MODEL} / 対話: data[{args.start}:{args.end}]")
    all_labels = []
    for dialogue in data[args.start : args.end]:
        dialogue_id = dialogue["dialogue_id"]
        print(dialogue_id)
        all_labels.append(
            {"dialogue_id": dialogue_id, "labels": label_dataset(dialogue["dialog"])}
        )
        with SAVE_PATH.open("w", encoding="utf-8") as f:
            json.dump(all_labels, f, ensure_ascii=False, indent=4)

    print(
        f"\nAPI呼び出し {usage_total['calls']}回 / {usage_total['sec']:.1f}s / "
        f"入力 {usage_total['input_tokens']} tokens / 出力 {usage_total['output_tokens']} tokens"
    )
    print(f"保存完了: {SAVE_PATH}")


if __name__ == "__main__":
    main()
