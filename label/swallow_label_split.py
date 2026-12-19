# 属性ごとに呼び出しを分けて判定する比較実験用のプログラム（swallow_label.py の分割版）
#   1. gate（自己開示の有無）だけを、CHUNK_SIZE 発話ずつ判定する（prompts/split/gate.md）
#   2. 自己開示有り（"1"）の発話だけを、属性のグループごとに別の呼び出しで1発話ずつ判定する（prompts/split/attribute.md）
#      プロンプトには判定するグループの属性の定義だけを入れ、他の属性の定義・ルール・例は入れない
#      グループは --attrs で指定する（カンマで区切ると別の呼び出し、+ でつなぐと同じ呼び出しで判定する）
#      属性の判定は発話の中の語句だけで行い、context（前の発話）は渡さない（gate には従来どおり context を渡す）
#      以前は指示語（それ・その など）があるときだけ直前の1発話を渡していたが、同じ発話の中を指す指示語にも反応して
#      発話外の文を根拠にする誤りが出たため、2026-12-13 にやめた
#      出力する属性の順番は、--attrs の順ではなく definitions.yaml の順にそろえる
# 定義ファイルは --defs で指定する（既定は definitions.yaml。swallow_label.py と同じ定義・ルール・例文）。
# types（発話の種類）を書いた定義ファイル（definitions_type.yaml）を使うと、その項目は
#   「理由 → 種類 → 値」の順に出力させ、値は種類から変換表で決める（本命案）。
#   モデル自身が出した値も <キー>_llm に残すので、1回の実行で中間案（モデルの値）とも比べられる。
#   gate で属性を判定するかどうかは、種類から決めた self_disclosure で決める。
# 出力の形式は swallow_label.py と同じ（types を使うと <キー>_type と <キー>_llm が増える）ので、
# test/view_dialogue.py で表示できる。
# 理由（*_reason）には最大文字数（REASON_MAX_CHARS, 既定600）を付けている。理由の中で語句の引用を繰り返し、
#   トークン上限に達する暴走を防ぐため（対話128 で発生。2026-12-17 追加）。
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from pathlib import Path
import json
import time
import argparse

from prompt_builder import render_item, load_definition
from output_path import next_output_path

import torch
import xgrammar as xgr
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers.integrations import sdpa_attention

# 2080 Ti 向けのメモリ対策（理由は swallow_label.py を参照）
if not hasattr(sdpa_attention, "use_gqa_in_sdpa"):
    raise RuntimeError(
        "transformers の sdpa_attention.use_gqa_in_sdpa が見つかりません。メモリ対策を見直してください。"
    )
sdpa_attention.use_gqa_in_sdpa = lambda attention_mask, key: False

PROJECT_ROOT = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser()
parser.add_argument(
    "--corpus",
    type=Path,
    default=PROJECT_ROOT / "corpus" / "esconv-ja" / "ESconvja.json",
)
# 判定する対話の範囲（コーパスの添字。data[start:end] を処理する）
parser.add_argument("--start", type=int, default=0)
parser.add_argument("--end", type=int, default=350)
# 判定する属性のキー（definitions.yaml の key）
# カンマで区切った単位が1回の呼び出しになり、+ でつないだ属性は同じ呼び出しでまとめて判定する
# 既定: 生活への支障・心理的抵抗は1属性ずつ、否定的側面と内面性は2つまとめて判定する
parser.add_argument(
    "--attrs",
    default="Disruption_life,psychological_resistance,negative_aspects+introspection",
)
# 定義ファイル（types を使う比較では definitions_type.yaml を指定する）
parser.add_argument("--defs", type=Path, default=PROJECT_ROOT / "definitions_type.yaml")
args = parser.parse_args()
CORPUS_PATH = args.corpus.expanduser().resolve()

DEF_PATH = args.defs.expanduser().resolve()
GATE_PROMPT_PATH = PROJECT_ROOT / "prompts/split/gate.md"
ATTR_PROMPT_PATH = PROJECT_ROOT / "prompts/split/attribute.md"
SAVE_PATH = next_output_path(
    PROJECT_ROOT / "output_label_data", "swallow_label_split_output"
)

MODEL_REPO = "tokyotech-llm/Llama-3.1-Swallow-8B-Instruct-v0.5"
QUANT = os.getenv("SWALLOW_QUANT", "4bit")
N_CTX = int(os.getenv("LLAMA_N_CTX", "8192"))
MAX_OUTPUT_TOKENS = int(os.getenv("LLAMA_N_TOKENS", "4096"))
REASON_MAX_CHARS = int(os.getenv("REASON_MAX_CHARS", "600"))
CHUNK_SIZE = int(os.getenv("LLAMA_CHUNK_SIZE", "6"))  # gate を1回で判定する発話数
CONTEXT_MAX = int(os.getenv("LLAMA_CONTEXT_MAX", "6"))

if QUANT not in ("4bit", "8bit"):
    raise ValueError('SWALLOW_QUANTは "4bit" か "8bit" にしてください。')
if MAX_OUTPUT_TOKENS >= N_CTX:
    raise ValueError("LLAMA_N_TOKENSはLLAMA_N_CTXよりも小さくしてください。")
if CHUNK_SIZE < 1 or CONTEXT_MAX < 0:
    raise ValueError(
        "LLAMA_CHUNK_SIZEは1以上、LLAMA_CONTEXT_MAXは0以上にしてください。"
    )
if not torch.cuda.is_available():
    raise RuntimeError(
        "GPUが見つかりません。bitsandbytesの量子化にはCUDA版のPyTorchとNVIDIA GPUが必要です。"
    )


# ---------- プロンプトの組み立て ----------
definitions = load_definition(DEF_PATH)
attr_by_key = {item["key"]: item for item in definitions["attributes"]}
# 例: [["Disruption_life"], ["psychological_resistance"], ["negative_aspects", "introspection"]]
ATTR_GROUPS = [
    [k.strip() for k in group.split("+") if k.strip()]
    for group in args.attrs.split(",")
    if group.strip()
]
ALL_KEYS = [k for group in ATTR_GROUPS for k in group]
for k in ALL_KEYS:
    if k not in attr_by_key:
        raise ValueError(
            f"--attrs の {k} は {DEF_PATH.name} にありません（{list(attr_by_key)}）。"
        )
if len(ALL_KEYS) != len(set(ALL_KEYS)):
    raise ValueError("--attrs に同じ属性が2回以上指定されています。")
# 出力する属性の順番（definitions.yaml の順。--attrs の判定順には左右されない）
OUTPUT_ORDER = [k for k in attr_by_key if k in ALL_KEYS]


def type_table(item):
    """types（発話の種類）の {種類名: 値} を返す。types が無い項目は空の辞書"""
    table = {str(t["name"]): str(t["label"]) for t in item.get("types") or []}
    if not table:
        return table
    values = {str(v) for v in item["values"]}
    for name, label in table.items():
        if label not in values:
            raise ValueError(
                f"{item['key']} の種類「{name}」の値 {label} が values にありません。"
            )
    # 例の種類と値が変換表と食い違っていないかを起動時に確かめる
    for ex in item.get("example") or []:
        if table.get(ex.get("type")) != str(ex["label"]):
            raise ValueError(
                f"{item['key']} の例の種類と値が食い違っています: {ex['utterance']}"
            )
    return table


# キー → {種類名: 値}。types を書いていない項目は入れない
TYPE_TABLES = {
    item["key"]: type_table(item)
    for item in [definitions["gate"]] + [attr_by_key[k] for k in ALL_KEYS]
    if item.get("types")
}
GATE_KEY = definitions["gate"]["key"]  # self_disclosure


def group_name(group):
    return "+".join(group)


def short_name(key):
    # name は「①生活への支障(Disruption to daily life)」の形なので、番号と英語を除いた名前を使う
    return attr_by_key[key]["name"].lstrip("①②③④⑤").split("(")[0].strip()


def fill(template, mapping):
    for name, value in mapping.items():
        template = template.replace("{{" + name + "}}", value)
    if "{{" in template:
        raise ValueError("プロンプトに置換されていないプレースホルダーが残っています。")
    return template


def method_line(subject, reason_key, type_key):
    if type_key is None:
        return f"- {subject}、まず{reason_key}判定理由を1〜2文で簡潔に書き、その理由に沿って値を決める。"
    return (
        f"- {subject}、まず{reason_key}判定理由を1〜2文で簡潔に書き、"
        f"次に{type_key}発話の種類を1つ選び、その種類に沿って値を決める。"
    )


# types が無い定義ファイルでは、types を導入する前とまったく同じ指示文になる
GATE_TYPE_KEY = f"{GATE_KEY}_type" if GATE_KEY in TYPE_TABLES else None
gate_instructions = fill(
    GATE_PROMPT_PATH.read_text(encoding="utf-8"),
    {
        "GATE": render_item(definitions["gate"]),
        "METHOD": method_line(
            "各発話では",
            " sd_reason で自己開示の有無の",
            GATE_TYPE_KEY and f" {GATE_TYPE_KEY} で",
        ),
        "KEYS": "\n".join(
            ["- turn_num: 発話番号", "- sd_reason: 自己開示の有無の判定理由"]
            + (
                [
                    f"- {GATE_TYPE_KEY}: 発話の種類（自己開示の有無の「種類」から1つ選ぶ）"
                ]
                if GATE_TYPE_KEY
                else []
            )
            + [f"- {GATE_KEY}: 自己開示の有無の判定結果"]
        ),
    },
)


def attr_keys_text(k):
    lines = [f"- {k}_reason: 「{short_name(k)}」の判定理由"]
    if k in TYPE_TABLES:
        lines.append(
            f"- {k}_type: 「{short_name(k)}」の発話の種類（「種類」から1つ選ぶ）"
        )
    lines.append(f"- {k}: 「{short_name(k)}」の判定結果")
    return "\n".join(lines)


attr_template = ATTR_PROMPT_PATH.read_text(encoding="utf-8")
attr_instructions = {
    group_name(group): fill(
        attr_template,
        {
            # 例: 「否定的な側面」と「内面性の有無」
            "ATTR_NAMES": "と".join(f"「{short_name(k)}」" for k in group),
            "ATTRIBUTES": "\n\n".join(render_item(attr_by_key[k]) for k in group),
            "KEYS": "\n".join(attr_keys_text(k) for k in group),
            "METHOD": method_line(
                "各属性について",
                "",
                # 例: 「 Disruption_life_type で」。種類のある属性が無いグループは None（従来と同じ文）
                (
                    " "
                    + "・".join(f"{k}_type" for k in group if k in TYPE_TABLES)
                    + " で"
                    if any(k in TYPE_TABLES for k in group)
                    else None
                ),
            ),
        },
    )
    for group in ATTR_GROUPS
}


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

# 段階ごとの所要時間と呼び出し回数（最後に表示する）
stats = {"gate": {"calls": 0, "sec": 0.0, "out_tokens": 0}}
stats.update(
    {group_name(g): {"calls": 0, "sec": 0.0, "out_tokens": 0} for g in ATTR_GROUPS}
)
# types を使う項目で、種類から決めた値とモデル自身の値が食い違った件数（最後に表示する）
type_mismatch = {k: {"total": 0, "mismatch": 0} for k in TYPE_TABLES}


# ---------- 共通処理 ----------
def obj(properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties.keys()),
        "additionalProperties": False,
    }


# maxLength: 理由の中で同じ語句を繰り返し、文字列が閉じないままトークン上限に達する暴走を防ぐ
#   （上限で文字列を閉じさせ、次のキーへ進ませる）
REASON = {"type": "string", "minLength": 1, "maxLength": REASON_MAX_CHARS}


def value_props(item):
    """「(種類) → 値」のスキーマ。types がある項目は 種類 → 値 の順に出力させる"""
    key = item["key"]
    props = {}
    if key in TYPE_TABLES:
        props[f"{key}_type"] = {"type": "string", "enum": list(TYPE_TABLES[key])}
    props[key] = {"type": "string", "enum": [str(v) for v in item["values"].keys()]}
    return props


def apply_type(result, key):
    """types がある項目は、値を種類から決め直し、モデル自身の値を <キー>_llm に残す"""
    if key not in TYPE_TABLES:
        return {key: result[key]}
    llm_value = result[key]
    value = TYPE_TABLES[key][result[f"{key}_type"]]
    type_mismatch[key]["total"] += 1
    type_mismatch[key]["mismatch"] += value != llm_value
    return {f"{key}_type": result[f"{key}_type"], key: value, f"{key}_llm": llm_value}


def array_of(items):
    # 件数と turn_num の順番を入力と同じに固定する（swallow_label.py と同じ）
    return {
        "type": "array",
        "prefixItems": items,
        "minItems": len(items),
        "items": False,
    }


def to_input(item):
    return {
        "turn_num": item["turn_num"],
        "speaker": item["speaker"],
        "content": item["content"],
    }


def generate(stage, system, targets, context, schema):
    """1回の呼び出しで targets を判定し、turn_num をキーにした辞書で返す"""
    # context が None のとき（属性の判定）は、入力に context のキー自体を入れない
    payload = {"targets": [to_input(x) for x in targets]}
    if context is not None:
        payload = {"context": [to_input(x) for x in context], **payload}
    input_json = json.dumps(payload, ensure_ascii=False)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": input_json},
    ]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    ).to(model.device)
    prompt_tokens = inputs["input_ids"].shape[1]
    max_tokens = min(MAX_OUTPUT_TOKENS, N_CTX - prompt_tokens)
    if max_tokens < 50 * len(targets):
        raise RuntimeError(
            f"コンテキストが足りません（入力 {prompt_tokens} tokens / N_CTX {N_CTX}）。"
        )

    compiled = grammar_compiler.compile_json_schema(
        json.dumps(schema), any_whitespace=False, separators=(", ", ": ")
    )
    start = time.perf_counter()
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
    sec = time.perf_counter() - start

    new_tokens = output[0, prompt_tokens:]
    if new_tokens.shape[0] >= max_tokens and new_tokens[-1].item() not in eos_ids:
        raise RuntimeError(
            "出力がトークン上限で途切れました。LLAMA_N_TOKENSを増やしてください。"
        )
    result = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    print(
        f"  [{stage}] {sec:.2f}s (入力 {prompt_tokens} / 出力 {new_tokens.shape[0]} tokens)"
    )
    print("   ", result)

    s = stats[stage]
    s["calls"] += 1
    s["sec"] += sec
    s["out_tokens"] += int(new_tokens.shape[0])

    try:
        result_list = json.loads(result)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"モデルの出力をJSONとして読めませんでした: {e}") from e
    by_turn = {r["turn_num"]: r for r in result_list}
    for x in targets:
        if x["turn_num"] not in by_turn:
            raise RuntimeError(f"turn_num {x['turn_num']} の判定結果がありません。")
    return by_turn


# dialog[i] の直前から、seeker と supporter の両方の発話が入るまでさかのぼる（swallow_label.py と同じ）
def context_before(dialog, i, max_turns=CONTEXT_MAX):
    ctx, seen = [], set()
    for j in range(i - 1, max(-1, i - 1 - max_turns), -1):
        ctx.insert(0, dialog[j])
        seen.add(dialog[j]["speaker"])
        if len(seen) == 2:
            break
    return ctx


# ---------- 段階1: gate ----------
def judge_gate(dialog):
    labels = {}
    for i in range(0, len(dialog), CHUNK_SIZE):
        chunk = dialog[i : i + CHUNK_SIZE]
        schema = array_of(
            [
                obj(
                    {
                        "turn_num": {"const": x["turn_num"]},
                        "sd_reason": REASON,
                        **value_props(
                            definitions["gate"]
                        ),  # (self_disclosure_type →) self_disclosure
                    }
                )
                for x in chunk
            ]
        )
        labels.update(
            generate(
                "gate", gate_instructions, chunk, context_before(dialog, i), schema
            )
        )
    return labels


# ---------- 段階2: 属性のグループごと・1発話ずつ（発話のみで判定し、context は渡さない） ----------
def judge_attributes(group, dialog, i):
    x = dialog[i]
    properties = {"turn_num": {"const": x["turn_num"]}}
    for key in group:
        # 属性ごとに「理由 → (種類 →) 値」の順で出力させる
        properties[f"{key}_reason"] = REASON
        properties.update(value_props(attr_by_key[key]))
    name = group_name(group)
    r = generate(
        name,
        attr_instructions[name],
        [x],
        None,  # context を渡さない（入力に context のキーを入れない）
        array_of([obj(properties)]),
    )
    return {k: v for k, v in r[x["turn_num"]].items() if k != "turn_num"}


def label_dialog(dialog):
    gate = judge_gate(dialog)
    merged = []
    for i, x in enumerate(dialog):
        g = gate[x["turn_num"]]
        row = {
            "turn_num": x["turn_num"],
            "speaker": x["speaker"],
            "content": x["content"],
            "sd_reason": g["sd_reason"],
            **apply_type(
                g, GATE_KEY
            ),  # (self_disclosure_type →) self_disclosure (→ self_disclosure_llm)
        }
        if row[GATE_KEY] == "1":
            results = {}
            for group in ATTR_GROUPS:  # 判定は --attrs のグループ単位
                results.update(judge_attributes(group, dialog, i))
            for key in OUTPUT_ORDER:  # 出力は definitions.yaml の順に並べ直す
                row[f"{key}_reason"] = results[f"{key}_reason"]
                row.update(apply_type(results, key))
        merged.append(row)
    return merged


def main():
    print(
        f"定義ファイル: {DEF_PATH} / 種類（types）を使う項目: {list(TYPE_TABLES) or 'なし'}"
    )
    print(
        f"判定する属性（1回の呼び出し単位）: {ATTR_GROUPS} / 対話: data[{args.start}:{args.end}]"
    )
    all_labels = []
    for dialogue in data[args.start : args.end]:
        dialogue_id = dialogue["dialogue_id"]
        print(dialogue_id)
        all_labels.append(
            {"dialogue_id": dialogue_id, "labels": label_dialog(dialogue["dialog"])}
        )
        with SAVE_PATH.open("w", encoding="utf-8") as f:
            json.dump(all_labels, f, ensure_ascii=False, indent=4)

    print("\n段階ごとの所要時間")
    total = 0.0
    for stage, s in stats.items():
        total += s["sec"]
        print(
            f"  {stage}: {s['calls']}回 / {s['sec']:.1f}s / 出力 {s['out_tokens']} tokens"
        )
    print(f"  合計: {total:.1f}s")
    if type_mismatch:
        print("\n種類から決めた値と、モデル自身の値（<キー>_llm）の食い違い")
        for key, m in type_mismatch.items():
            rate = m["mismatch"] / m["total"] if m["total"] else 0.0
            print(f"  {key}: {m['mismatch']}/{m['total']}件（{rate:.1%}）")
    print(f"保存完了: {SAVE_PATH}")


if __name__ == "__main__":
    main()
