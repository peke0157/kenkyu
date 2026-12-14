# 工夫前の条件（定義と例だけを渡す）で、Swallow にラベルを付けさせるプログラム
#   - プロンプト: 11/26 のコミット 58f00f2 の prompts/self-disclosure.md（test/self-disclosure_58f00f2.md）。
#     理由の書き方の禁止指示（15018bd で追加）を入れる前の版
#   - 定義ファイル: 11/30 のコミット 3a6d225 の definitions.yaml（test/definiton_test.yaml）。定義と例だけで、rules は無い
# swallow_label.py をもとにしている。swallow_label_15018bd.py（禁止指示を追加した条件）とは、プロンプトと既定の定義ファイルだけが違う。
#
# 当時（elyza_label.py）の条件にそろえるため、swallow_label.py と次の点を変えている
#   - プロンプトは test/self-disclosure_58f00f2.md（「〜しろ」「〜するな」の形の指示）
#   - 定義の埋め込みは当時の形（定義 → 値 → 例）。例は「発話 → 値」だけで、例の理由と判定ルール（rules）は入れない
#     （definiton_test.yaml には rules が無い。--defs で別の定義ファイルを使っても、rules と例の理由はプロンプトに入らない）
#   - 理由は1つの reason だけ。自己開示の有無に関わらず、自己開示と4属性の値をすべて出力させる
#     （自己開示無しなら4属性を "0" にするのはプロンプトの指示だけで、スキーマでは縛らない。当時と同じ）
#   - context（前の発話）は渡さない
#   - 1回の呼び出しで1発話だけを判定する（発話単位）。swallow_label_split.py の属性の判定（context なし・1発話ずつ）と
#     条件をそろえ、比べたときの差がプロンプトの違いによるものになるようにするため（2026-12-14）。
#     そのため LLAMA_CHUNK_SIZE は使わない。自己開示の有無も同じ呼び出しで、context なしで判定する
#     （split の gate は6発話ずつ・context ありなので、自己開示の有無の条件だけは split と違う）
# GPU（CUDA）が必須。silver（RTX 2080 Ti, 11GB）で動かす前提。使う GPU は CUDA_VISIBLE_DEVICES で選ぶ（既定は 0 番）。
# モデル・量子化・メモリ対策・出力を JSON スキーマで縛る方法は swallow_label.py と同じ。
# turn_num の順番と件数をスキーマで固定するのも swallow_label.py と同じ（当時のずれの不具合は再現しない）。
# reason には最大文字数（REASON_MAX_CHARS, 既定600）を付けている。当時には無い制約で、reason の中で出力が暴走するのを防ぐため（2026-12-14）。
#
# 使い方:
#   python test/swallow_label_58f00f2.py                        # data[0:350]（dialogue_id 1〜350）
#   python test/swallow_label_58f00f2.py --start 350 --end 700  # dialogue_id 351〜700
#   python test/swallow_label_58f00f2.py --defs definitions.yaml   # 今の定義ファイル（定義と例だけを使う）で動かす
#   CUDA_VISIBLE_DEVICES=1 python test/swallow_label_58f00f2.py   # 1番の GPU で動かす
# 出力: output_label_data/swallow_label_58f00f2_output_<番号>.json
#   各発話のキーは turn_num, speaker, content, reason, self_disclosure, Disruption_life, negative_aspects,
#   introspection, psychological_resistance（reason は自己開示と4属性に共通の理由）
# 置き場所: test/（否定形の指示・定義と例だけの条件を再現する実験用のファイルを test/ にまとめている）
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
# VRAMの断片化を減らす（torch を import する前に設定する必要がある）
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from pathlib import Path
import json
import time
import argparse

import sys

# test/ に置いているので、label/ の共通モジュール（prompt_builder・output_path）を読めるようにする
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "label"))
from prompt_builder import load_definition  # noqa: E402
from output_path import next_output_path  # noqa: E402

import torch
import xgrammar as xgr
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers.integrations import sdpa_attention

# 2080 Ti 向けのメモリ対策（理由は swallow_label.py を参照）
if not hasattr(sdpa_attention, "use_gqa_in_sdpa"):
    raise RuntimeError("transformers の sdpa_attention.use_gqa_in_sdpa が見つかりません。メモリ対策を見直してください。")
sdpa_attention.use_gqa_in_sdpa = lambda attention_mask, key: False

PROJECT_ROOT = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser()
parser.add_argument(
    "--corpus",
    type=Path,
    default=PROJECT_ROOT / "corpus" / "esconv-ja" / "ESconvja.json",
)
# 判定する対話の範囲（コーパスの添字。data[start:end] を処理する。dialogue_id は添字＋1）
parser.add_argument("--start", type=int, default=0)
parser.add_argument("--end", type=int, default=350)
# 定義ファイル（定義・値・例だけを使う。rules と例の理由は使わない）
parser.add_argument("--defs", type=Path, default=PROJECT_ROOT / "test" / "definiton_test.yaml")
args = parser.parse_args()
CORPUS_PATH = args.corpus.expanduser().resolve()
DEF_PATH = args.defs.expanduser().resolve()

PROMPT_PATH = PROJECT_ROOT / "test/self-disclosure_58f00f2.md"
SAVE_PATH = next_output_path(PROJECT_ROOT / "output_label_data", "swallow_label_58f00f2_output")

MODEL_REPO = "tokyotech-llm/Llama-3.1-Swallow-8B-Instruct-v0.5"
QUANT = os.getenv("SWALLOW_QUANT", "4bit")
N_CTX = int(os.getenv("LLAMA_N_CTX", "8192"))
MAX_OUTPUT_TOKENS = int(os.getenv("LLAMA_N_TOKENS", "4096"))
# reason の最大文字数（1つの reason に5項目分の理由を書くので、1〜2文より長めに取る）
REASON_MAX_CHARS = int(os.getenv("REASON_MAX_CHARS", "600"))

if QUANT not in ("4bit", "8bit"):
    raise ValueError('SWALLOW_QUANTは "4bit" か "8bit" にしてください。')
if N_CTX < 2048:
    raise ValueError("LLAMA_N_CTXは2048以上にしてください。")
if MAX_OUTPUT_TOKENS >= N_CTX:
    raise ValueError("LLAMA_N_TOKENSはLLAMA_N_CTXよりも小さくしてください。")
if not torch.cuda.is_available():
    raise RuntimeError(
        "GPUが見つかりません。bitsandbytesの量子化にはCUDA版のPyTorchとNVIDIA GPUが必要です。"
    )


# ---------- プロンプトの組み立て（58f00f2〜3a6d225 の時点の elyza_label.py と同じ形） ----------
def render_item_legacy(item):
    """1項目の定義をテキスト化する（定義 → 値 → 例）。例は「発話 → 値」だけで、理由とルールは入れない"""
    lines = [
        f"## {item['name']} (キー: {item['key']})",
        f"定義: {str(item['definition']).strip()}",
        "値:",
    ]
    for value, desc in item.get("values", {}).items():
        lines.append(f'- "{value}": {desc}')
    examples = item.get("example") or []
    if examples:
        lines.append("例:")
        for ex in examples:
            lines.append(f'- 発話: {ex["utterance"]} → "{ex["label"]}"')
    return "\n".join(lines)


def build_instructions_legacy(template, defs):
    text = template.replace("{{GATE}}", render_item_legacy(defs["gate"]))
    text = text.replace(
        "{{DEFINITIONS}}",
        "\n\n".join(render_item_legacy(item) for item in defs["attributes"]),
    )
    if "{{" in text:
        raise ValueError("プロンプトに置換されていないプレースホルダーが残っています。")
    return text


definitions = load_definition(DEF_PATH)
instructions = build_instructions_legacy(PROMPT_PATH.read_text(encoding="utf-8"), definitions)
LABEL_ITEMS = [definitions["gate"]] + list(definitions["attributes"])


# ---------- モデルの読み込み ----------
with CORPUS_PATH.open("r", encoding="utf-8") as f:
    data = json.load(f)

if QUANT == "4bit":
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
else:
    quant_config = BitsAndBytesConfig(load_in_8bit=True)

tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_REPO,
    quantization_config=quant_config,
    dtype=torch.float16,
    device_map={"": 0},
)
model.eval()

grammar_compiler = xgr.GrammarCompiler(
    xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=model.config.vocab_size)
)
eos_ids = model.generation_config.eos_token_id
eos_ids = set(eos_ids if isinstance(eos_ids, list) else [eos_ids])


def make_response_schema(turn_nums):
    """各発話は turn_num → reason → 自己開示と4属性の値 の順（58f00f2〜15018bd の時点と同じキー）"""

    def item_schema(turn_num):
        properties = {
            "turn_num": {"const": turn_num},  # この位置の turn_num を固定
            # maxLength: reason の中にラベルまで書いて "]} ]} …" を繰り返し、文字列が閉じないまま
            # トークン上限に達する暴走を防ぐ（上限で文字列を閉じさせ、ラベルのキーへ進ませる）。
            # 当時（llama.cpp 版）には無かった制約（2026-12-14 追加）
            "reason": {"type": "string", "minLength": 1, "maxLength": REASON_MAX_CHARS},
        }
        for item in LABEL_ITEMS:
            properties[item["key"]] = {
                "type": "string",
                "enum": [str(v) for v in item["values"].keys()],
            }
        return {
            "type": "object",
            "properties": properties,
            "required": list(properties.keys()),
            "additionalProperties": False,
        }

    # 件数と turn_num の順番を入力と同じに固定する（swallow_label.py と同じ）
    return {
        "type": "array",
        "prefixItems": [item_schema(n) for n in turn_nums],
        "minItems": len(turn_nums),
        "items": False,
    }


def judge_utterance(item):
    """1発話だけを判定する。入力は判定する発話1つだけのリスト（context は渡さない）"""
    text = [item]
    input_data = [{"turn_num": item["turn_num"], "speaker": item["speaker"], "content": item["content"]}]
    messages = [
        {"role": "system", "content": instructions},
        {"role": "user", "content": json.dumps(input_data, ensure_ascii=False)},
    ]
    print(messages[1])  # システムプロンプトは長いので、入力（user）だけを表示する

    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    ).to(model.device)
    prompt_tokens = inputs["input_ids"].shape[1]
    max_tokens = min(MAX_OUTPUT_TOKENS, N_CTX - prompt_tokens)
    if max_tokens < 50 * len(text):
        raise RuntimeError(
            f"コンテキストが足りません（入力 {prompt_tokens} tokens / N_CTX {N_CTX}）。"
            "LLAMA_N_CTXを大きくしてください。"
        )

    schema = make_response_schema([item["turn_num"] for item in text])
    compiled = grammar_compiler.compile_json_schema(
        json.dumps(schema), any_whitespace=False, separators=(", ", ": ")
    )

    start_time = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            do_sample=False,
            temperature=None,
            top_p=None,
            max_new_tokens=max_tokens,
            logits_processor=[xgr.contrib.hf.LogitsProcessor(compiled)],
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output[0, prompt_tokens:]
    result = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    print("モデルの生出力:", repr(result))
    if new_tokens.shape[0] >= max_tokens and new_tokens[-1].item() not in eos_ids:
        raise RuntimeError(
            "出力がトークン上限で途切れました。"
            "LLAMA_N_TOKENSを増やしてください。"
        )
    print(
        f"{time.perf_counter() - start_time: .2f}s"
        f"(入力: {prompt_tokens} tokens, 出力: {new_tokens.shape[0]} tokens)"
    )

    try:
        result_list = json.loads(result)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"モデルの出力をJSONとして読めませんでした: {e}") from e

    # モデルの判定結果に、元の発話（speaker・content）を turn_num で照合して付け足す
    by_turn = {r.get("turn_num"): r for r in result_list}
    merged = []
    for src in text:
        label = by_turn.get(src["turn_num"])
        if label is None:
            raise RuntimeError(f"turn_num {src['turn_num']} の判定結果がありません。")
        merged.append(
            {
                "turn_num": src["turn_num"],
                "speaker": src["speaker"],
                "content": src["content"],
                **{k: v for k, v in label.items() if k != "turn_num"},
            }
        )
    return merged


def label_dataset(dialog):
    """発話を1つずつ判定する（前の発話は渡さない）"""
    labels = []
    for item in dialog:
        labels.extend(judge_utterance(item))
    return labels


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)} / 量子化: {QUANT} / 判定の単位: 1発話ずつ（context なし）")
    print(f"プロンプト: {PROMPT_PATH.name} / 定義ファイル: {DEF_PATH.name} / 対話: data[{args.start}:{args.end}]")
    all_labels = []
    for dialogue in data[args.start : args.end]:
        dialogue_id = dialogue["dialogue_id"]
        print(dialogue_id)
        all_labels.append({"dialogue_id": dialogue_id, "labels": label_dataset(dialogue["dialog"])})
        with SAVE_PATH.open("w", encoding="utf-8") as f:
            json.dump(all_labels, f, ensure_ascii=False, indent=4)
    print(f"保存完了: {SAVE_PATH}")


if __name__ == "__main__":
    main()
