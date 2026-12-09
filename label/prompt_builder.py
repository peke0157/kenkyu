# definitions.yaml とプロンプトのテンプレート（prompts/*.md）から、モデルに渡す指示文を作るモジュール
# elyza_label.py と swallow_label.py で同じ指示文を使うため、ここにまとめている
from pathlib import Path

import yaml


def load_definition(path):
    with Path(path).open("r", encoding="utf-8") as p_f:
        defs = yaml.safe_load(p_f)
    if not isinstance(defs, dict) or "gate" not in defs or "attributes" not in defs:
        raise ValueError(f"{path} に gate と attributes が必要です。")
    return defs


# 1属性の定義をテキスト化（定義 → 値 → 種類 → 判定ルール → 例 の順）
# 種類（types）は definitions_type.yaml のように types を書いた項目だけに出る。
# types が無い項目（今の definitions.yaml）の出力は、types を導入する前と同じ。
def render_item(item):
    lines = [
        f"## {item['name']} (キー: {item['key']})",
        f"定義: {str(item['definition']).strip()}",
        "値:",
    ]
    for value, desc in item.get("values", {}).items():
        lines.append(f'- "{value}": {desc}')
    types = item.get("types") or []
    if types:
        lines.append("種類（上から順に検討し、1つ選ぶ。選んだ種類で値が決まる）:")
        for t in types:
            lines.append(f'- {t["name"]}: {str(t["description"]).strip()} → "{t["label"]}"')
    rules = item.get("rules") or []
    if rules:
        lines.append("判定ルール:")
        for rule in rules:
            lines.append(f"- {str(rule).strip()}")
    examples = item.get("example") or []
    if examples:
        lines.append("例:")
        for ex in examples:
            kind = f' 種類: {ex["type"]}' if ex.get("type") else ""
            lines.append(f'- 発話: {ex["utterance"]} 理由: {ex["reason"]}{kind} → "{ex["label"]}"')
    return "\n".join(lines)


# プロンプトの {{GATE}} と {{DEFINITIONS}} に定義を埋め込む
def build_instructions(template, defs):
    text = template.replace("{{GATE}}", render_item(defs["gate"]))
    text = text.replace(
        "{{DEFINITIONS}}",
        "\n\n".join(render_item(item) for item in defs["attributes"]),
    )
    if "{{" in text:
        raise ValueError("プロンプトに置換されていないプレースホルダーが残っています。")
    return text
