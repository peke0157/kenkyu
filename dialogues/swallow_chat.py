"""Llama 3.1 Swallow 8B Instruct v0.5 によるベースライン対話、自己開示判定モデル無し

elyza_chat.py と同じプロンプト（prompts/chatprompt.md）・生成設定で、モデルだけを
公式の重み（tokyotech-llm/Llama-3.1-Swallow-8B-Instruct-v0.5）に替えたもの。
transformers で読み込み、bitsandbytes で量子化してGPU（silver: RTX 2080 Ti, 11GB）に載せる。

会話は outputs/chat/chat_swallow_output.json に、ESConv（日本語訳）と同じ形式で保存する。
起動するたびに1対話として追記し、1往復ごとに書き出す（途中で落ちても残る）。
同じ形式なので label/swallow_label.py --corpus にそのまま渡せる。
"""

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
# VRAMの断片化を減らす。torch を import する前に設定する必要がある
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import json
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers.integrations import sdpa_attention

# 2080 Ti 向けのメモリ対策（label/swallow_label.py と同じ）:
# GQA で enable_gqa=True を SDPA に渡すと省メモリの計算方法が使えないため、常に False にする。
# 計算結果は同じ。transformers を上げたら効いているか確認すること。
if not hasattr(sdpa_attention, "use_gqa_in_sdpa"):
    raise RuntimeError("transformers の sdpa_attention.use_gqa_in_sdpa が見つかりません。メモリ対策を見直してください。")
sdpa_attention.use_gqa_in_sdpa = lambda attention_mask, key: False

BASE_DIR = Path(__file__).resolve().parent
PROMPT_PATH = BASE_DIR.parent / "prompts" / "chatprompt.md"
SAVE_OUTPUT_PATH = BASE_DIR.parent / "outputs" / "chat" / "chat_swallow_output.json"
MAX_HISTORY_TURNS = 10

MODEL_REPO = "tokyotech-llm/Llama-3.1-Swallow-8B-Instruct-v0.5"
# 量子化の方法: "4bit"（NF4, 約6GB）か "8bit"（約9GB）。fp16（約16GB）は11GBに載らない
QUANT = os.getenv("SWALLOW_QUANT", "4bit")
# elyza_chat.py の n_ctx / seed に合わせる
N_CTX = 4096
SEED = 42
# elyza_chat.py と同じ生成設定
GENERATION_OPTIONS = {
    "max_new_tokens": 256,
    "do_sample": True,
    "temperature": 0.6,
    "top_p": 0.9,
}

if QUANT not in ("4bit", "8bit"):
    raise ValueError('SWALLOW_QUANTは "4bit" か "8bit" にしてください。')


def load_model():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "GPUが見つかりません。bitsandbytesの量子化にはCUDA版のPyTorchとNVIDIA GPUが必要です。"
        )
    # 2080 Ti（Turing世代）は bfloat16 が遅いため、計算は float16 で行う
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
    return tokenizer, model


def generate_reply(tokenizer, model, system_prompt, messages):
    # Swallow 公式のチャットテンプレートでトークン化する
    inputs = tokenizer.apply_chat_template(
        [{"role": "system", "content": system_prompt}, *messages],
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    prompt_tokens = inputs["input_ids"].shape[1]
    if prompt_tokens + GENERATION_OPTIONS["max_new_tokens"] > N_CTX:
        # elyza_chat.py（llama.cpp）のコンテキスト長超過と同じく ValueError にする
        raise ValueError(f"入力が長すぎます（{prompt_tokens} tokens / N_CTX {N_CTX}）")

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            **GENERATION_OPTIONS,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output[0, prompt_tokens:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def load_saved_dialogues():
    if not SAVE_OUTPUT_PATH.exists():
        return []
    with SAVE_OUTPUT_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_dialogues(dialogues):
    """一時ファイルに書いてから置き換え、書き込み途中で落ちても前の内容が壊れないようにする"""
    SAVE_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = SAVE_OUTPUT_PATH.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(dialogues, f, ensure_ascii=False, indent=2)
    tmp_path.replace(SAVE_OUTPUT_PATH)


def chatbot():
    system_prompt = PROMPT_PATH.read_text(encoding="utf-8")
    tokenizer, model = load_model()
    torch.manual_seed(SEED)

    # 今回の対話を ESConv と同じ形式（dialogue_id, dialog[turn_num, speaker, content]）で追記する
    dialogues = load_saved_dialogues()
    dialogue = {
        "dialogue_id": max((d["dialogue_id"] for d in dialogues), default=0) + 1,
        "model": MODEL_REPO,
        "quant": QUANT,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "dialog": [],
    }
    dialogues.append(dialogue)

    def add_turn(speaker, content):
        dialogue["dialog"].append(
            {"turn_num": len(dialogue["dialog"]) + 1, "speaker": speaker, "content": content}
        )

    history = []
    print("今の気分はどうですか？？")
    while True:
        try:
            user_input = input("Seeker: ")
        except (EOFError, KeyboardInterrupt):
            print("\n今日もお疲れ様でした。")
            break

        if user_input.strip().lower() == "exit":
            print("今日もお疲れ様でした。")
            break
        if not user_input.strip():
            continue

        messages = history + [{"role": "user", "content": user_input}]
        try:
            answer = generate_reply(tokenizer, model, system_prompt, messages)
        except ValueError as exc:  # コンテキスト長超過など
            print(f"応答を生成できませんでした: {exc}")
            continue

        if not answer:
            print("応答が空だったため、もう一度入力してください。")
            continue

        print(f"Supporter:  {answer}")
        add_turn("seeker", user_input)
        add_turn("supporter", answer)
        save_dialogues(dialogues)
        history = (messages + [{"role": "assistant", "content": answer}])[
            -2 * MAX_HISTORY_TURNS :
        ]

    if dialogue["dialog"]:
        print(f"会話を保存しました: {SAVE_OUTPUT_PATH}（dialogue_id={dialogue['dialogue_id']}）")


if __name__ == "__main__":
    chatbot()
