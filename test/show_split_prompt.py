# prompts/split/gate.md と prompts/split/attribute.md の {{項目}} に、何が入るかを表示する
# label/swallow_label_split.py と同じ組み立て方で値を作る（モデルや GPU は使わない）
#   - gate.md: GATE / METHOD / KEYS
#   - attribute.md: --attrs のグループごとに ATTR_NAMES / ATTRIBUTES / KEYS / METHOD
# swallow_label_split.py の method_line・attr_keys_text・gate の KEYS を変えたら、ここも合わせて直すこと
# 表示の前に、types と例の種類・値が食い違っていないか（swallow_label_split.py が起動時に止まる誤り）を確かめる
# 属性の判定には context を渡さない（gate だけ直前の発話を context として渡す）。入力の JSON はここでは表示しない
# 使い方:
#   python test/show_split_prompt.py                       # 各 {{項目}} の中身を表示
#   python test/show_split_prompt.py --full                # 埋め込んだ後のプロンプト全文も表示
#   python test/show_split_prompt.py --only gate           # gate.md だけ（attr で attribute.md だけ）
#   python test/show_split_prompt.py --defs definitions.yaml --attrs Disruption_life,negative_aspects+introspection
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "label"))
from prompt_builder import render_item, load_definition  # noqa: E402

GATE_PROMPT_PATH = PROJECT_ROOT / "prompts/split/gate.md"
ATTR_PROMPT_PATH = PROJECT_ROOT / "prompts/split/attribute.md"

parser = argparse.ArgumentParser()
# 既定は swallow_label_split.py と同じ
parser.add_argument("--defs", type=Path, default=PROJECT_ROOT / "definitions_type.yaml")
parser.add_argument(
    "--attrs",
    default="Disruption_life,psychological_resistance,negative_aspects+introspection",
)
parser.add_argument("--only", choices=["gate", "attr"], help="片方のプロンプトだけ表示する")
parser.add_argument("--full", action="store_true", help="埋め込んだ後のプロンプト全文も表示する")
args = parser.parse_args()

defs_path = args.defs if args.defs.is_absolute() else (Path.cwd() / args.defs)
if not defs_path.exists():
    defs_path = PROJECT_ROOT / args.defs
definitions = load_definition(defs_path.resolve())
attr_by_key = {item["key"]: item for item in definitions["attributes"]}
groups = [[k.strip() for k in g.split("+") if k.strip()] for g in args.attrs.split(",") if g.strip()]
for k in (k for g in groups for k in g):
    if k not in attr_by_key:
        sys.exit(f"--attrs の {k} は {defs_path.name} にありません（{list(attr_by_key)}）。")

GATE_KEY = definitions["gate"]["key"]
HAS_TYPES = {
    item["key"]
    for item in [definitions["gate"], *definitions["attributes"]]
    if item.get("types")
}


# swallow_label_split.py の type_table と同じ確認。GPU を使わずに、定義ファイルの誤りで起動時に止まらないかを確かめる
def check_types(item):
    table = {str(t["name"]): str(t["label"]) for t in item.get("types") or []}
    if not table:
        return []
    values = {str(v) for v in item["values"]}
    errors = [
        f"{item['key']} の種類「{name}」の値 {label} が values にありません。"
        for name, label in table.items()
        if label not in values
    ]
    for ex in item.get("example") or []:
        if ex.get("type") not in table:
            errors.append(f"{item['key']} の例の種類「{ex.get('type')}」が types にありません: {ex['utterance']}")
        elif table[ex["type"]] != str(ex["label"]):
            errors.append(
                f"{item['key']} の例の値 {ex['label']} が種類「{ex['type']}」の値 {table[ex['type']]} と違います: {ex['utterance']}"
            )
    return errors


type_errors = [e for item in [definitions["gate"], *definitions["attributes"]] for e in check_types(item)]
if type_errors:
    sys.exit("定義ファイルの types と例が食い違っています（swallow_label_split.py は起動時に止まります）:\n- " + "\n- ".join(type_errors))


def short_name(key):
    return attr_by_key[key]["name"].lstrip("①②③④⑤").split("(")[0].strip()


def method_line(subject, reason_key, type_key):
    if type_key is None:
        return f"- {subject}、まず{reason_key}判定理由を1〜2文で簡潔に書き、その理由に沿って値を決める。"
    return (
        f"- {subject}、まず{reason_key}判定理由を1〜2文で簡潔に書き、"
        f"次に{type_key}発話の種類を1つ選び、その種類に沿って値を決める。"
    )


def attr_keys_text(k):
    lines = [f"- {k}_reason: 「{short_name(k)}」の判定理由"]
    if k in HAS_TYPES:
        lines.append(f"- {k}_type: 「{short_name(k)}」の発話の種類（「種類」から1つ選ぶ）")
    lines.append(f"- {k}: 「{short_name(k)}」の判定結果")
    return "\n".join(lines)


def gate_mapping():
    type_key = f"{GATE_KEY}_type" if GATE_KEY in HAS_TYPES else None
    return {
        "GATE": render_item(definitions["gate"]),
        "METHOD": method_line("各発話では", " sd_reason で自己開示の有無の", type_key and f" {type_key} で"),
        "KEYS": "\n".join(
            ["- turn_num: 発話番号", "- sd_reason: 自己開示の有無の判定理由"]
            + ([f"- {type_key}: 発話の種類（自己開示の有無の「種類」から1つ選ぶ）"] if type_key else [])
            + [f"- {GATE_KEY}: 自己開示の有無の判定結果"]
        ),
    }


def attr_mapping(group):
    typed = [k for k in group if k in HAS_TYPES]
    return {
        "ATTR_NAMES": "と".join(f"「{short_name(k)}」" for k in group),
        "ATTRIBUTES": "\n\n".join(render_item(attr_by_key[k]) for k in group),
        "KEYS": "\n".join(attr_keys_text(k) for k in group),
        "METHOD": method_line("各属性について", "", " " + "・".join(f"{k}_type" for k in typed) + " で" if typed else None),
    }


def fill(template, mapping):
    for name, value in mapping.items():
        template = template.replace("{{" + name + "}}", value)
    if "{{" in template:
        raise ValueError("プロンプトに置換されていないプレースホルダーが残っています。")
    return template


def show(title, template_path, mapping):
    bar = "=" * 70
    print(f"{bar}\n{title}（{template_path.relative_to(PROJECT_ROOT)}）\n{bar}")
    for name, value in mapping.items():
        print(f"\n----- {{{{{name}}}}} -----\n{value}")
    if args.full:
        print(f"\n----- 埋め込んだ後の全文 -----\n{fill(template_path.read_text(encoding='utf-8'), mapping)}")
    print()


print(f"定義ファイル: {defs_path.name}\n")
if args.only != "attr":
    show("gate", GATE_PROMPT_PATH, gate_mapping())
if args.only != "gate":
    for g in groups:
        show(f"attribute: {'+'.join(g)}", ATTR_PROMPT_PATH, attr_mapping(g))
