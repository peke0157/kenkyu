# kenkyu

日本語の対話生成と、発話の自己開示判定を試す研究・学習用リポジトリです。対話用スクリプトは `dialogues/`、入門用スクリプトは `intro/` にあり、応答方針は `prompts/` に置いています。分類モデルの `my_custom_bert/` はローカルで用意するファイルで、Gitの追跡対象ではありません。

## セットアップ

`requirements.txt` には対話・ラベル付け・評価用の依存ライブラリをまとめています。PyTorchは、GPUサーバー silver で `swallow_label.py` を動かすためにCUDA 12.6版（`torch==2.8.0+cu126`）を指定しています。CUDA版はGPUのない環境でもCPUで動きます。uvとpipのどちらでもインストールできます。`llama-cpp-python` はソースからビルドされるため、C/C++のビルドツール（`build-essential`・`cmake`）が必要です。

### uvを使う場合

[uv](https://docs.astral.sh/uv/) で仮想環境の作成とインストールを行います。`requirements.txt` の `--extra-index-url`（PyTorchのCUDA版の取得先）はuvでもそのまま読み込まれます。

```bash
# uv本体のインストール（未導入の場合のみ）
curl -LsSf https://astral.sh/uv/install.sh | sh

# リポジトリ直下に .venv を作成（.python-version により Python 3.13 が使われます）
uv venv

# requirements.txt の依存ライブラリを .venv にインストール
uv pip install -r requirements.txt
```

Pythonのバージョンは、リポジトリ直下の `.python-version`（`uv python pin 3.13` で作成）で3.13に固定しています。このため `uv venv` だけで、どのマシンでも開発環境と同じ3.13の仮想環境ができます。3.13が入っていなければuvが自動でダウンロードします。

`.python-version` はGitで管理しているので、silver など別のマシンでも `git pull` すれば取得できます。まだ取得していない環境では、次のどちらかで3.13を指定してください。

```bash
# 方法1：バージョンを直接指定して作る（.python-version は作られない）
uv venv --python 3.13

# 方法2：.python-version を作ってから作る（以降は uv venv だけで3.13になる）
uv python pin 3.13
uv venv
```

すでに3.13以外で `.venv` を作っていた場合は、上のどちらかで作り直してから `uv pip install -r requirements.txt` をやり直してください。作られた環境のバージョンは `.venv/bin/python --version` で確認できます。

スクリプトは、仮想環境を有効にしてから実行するか、`uv run` で実行します。

```bash
# 仮想環境を有効にする場合
source .venv/bin/activate
python dialogues/chat_keicyo_revised.py

# 有効にせずに実行する場合（リポジトリ直下の .venv が使われます）
uv run python dialogues/chat_keicyo_revised.py
```

`requirements.txt` を書き換えたときは、`uv pip sync requirements.txt` を使うと、ファイルに書かれていないライブラリを環境から削除して内容を完全に一致させられます。`llama-cpp-python` はソースからビルドされるため、C/C++のビルドツール（`build-essential`・`cmake`）が必要です。

### pipを使う場合

リポジトリ直下で、使用する仮想環境を有効にしてから依存ライブラリをインストールします。

```bash
python -m pip install -r requirements.txt
```

## 対話プログラム

| ファイル | 内容 | 主な参照先・実行上の注意 |
| --- | --- | --- |
| [`chat_keicyo_revised.py`](dialogues/chat_keicyo_revised.py) | 傾聴を重視する対話の修正版。直近の発話をBERTで自己開示判定し、その結果と会話履歴をOpenAI APIへ渡します。 | `prompts/keicyo_binary.md`、ローカルで用意する `my_custom_bert/`。移動後の参照パス調整が必要です（下記参照）。 |
| [`chat_keicyo.py`](dialogues/chat_keicyo.py) | 傾聴を重視する元の実験用スクリプト。BERTの判定結果を応答プロンプトに追加します。 | `prompts/keicyo.md`、`my_custom_bert/`。クラス0と1の解釈が確認用コードと一致せず、5段階の指示に対して判定結果は2クラスです。 |
| [`chat_kyokan.py`](dialogues/chat_kyokan.py) | 共感を重視する対話。BERTによる自己開示の有無も応答に反映します。 | `prompts/kyokan.md`、`my_custom_bert/`。起動時にこれらを読み込みます。 |
| [`chat_normal.py`](dialogues/chat_normal.py) | 通常の対話を試すスクリプト。 | `prompts/chatprompt.md`。起動時にGit管理外の `outputs/` のJSONを読みます。文字コード指定が `uft-8` になっているため、修正が必要です。 |
| [`elyza_chat.py`](dialogues/elyza_chat.py) | 量子化版 Llama-3-ELYZA-JP-8B（`llama-cpp-python`）を使う、自己開示判定なしのベースライン対話。会話履歴を直近10往復までモデルに渡します。 | `prompts/chatprompt.md`、GGUFモデル（下記参照）。メモリを約5.7GB使います（`n_ctx=4096`）。 |

ファイル名は `chat_keicyo.py` です（`chat_kecyo.py` ではありません）。`chat_keicyo_revised.py` は元のスクリプトを置き換えず、別ファイルとして保存しています。

### `elyza_chat.py` の実行

```bash
python dialogues/elyza_chat.py
```

モデルは環境変数 `LLAMA_MODEL_PATH`、Hugging Faceのキャッシュの順に探し、どちらにも無ければ `elyza/Llama-3-ELYZA-JP-8B-GGUF` からダウンロードします（約5GB）。`Seeker:` に入力すると `Supporter:` の返答が表示され、`exit` で終了します。

| 設定 | 値 | 内容 |
| --- | --- | --- |
| `n_ctx` | `4096` | コンテキスト長。8192にするとメモリ使用量が約0.5GB増えます |
| `n_threads` | `6` | CPUのスレッド数（Core i9-13900H のPコア数） |
| `n_gpu_layers` | `-1` | GPUに載せる層の数。CPU版の `llama-cpp-python` では無視されます（GPUサーバー用） |
| `seed` | `42` | 乱数の種。生成を再現するため |
| `max_tokens` / `temperature` / `top_p` | `256` / `0.6` / `0.9` | 1回の返答の長さの上限と、生成のばらつき |

WSLで実行する場合、既定のメモリ上限（搭載メモリの半分）ではVS Codeなどと同時に動かすとメモリ不足（OOM）で落ちることがあります。`C:\Users\<ユーザー名>\.wslconfig` に `memory=10GB` などを指定し、`wsl --shutdown` で再起動してください。CPU版での返答速度は1秒あたり約2トークンでした（メモリを6GBに制限した環境での実測）。

## ディレクトリ構成

Git追跡中のファイルを現在の配置に合わせて示しています。移動先がまだ未追跡のファイルも含め、移動前の存在しないパスと `.gitignore` で除外されたファイル・ディレクトリは含めていません。

```text
kenkyu/
├── .gitignore
├── .python-version
├── README.md
├── requirements.txt
├── dialogues/
│   ├── chat_keicyo.py
│   ├── chat_keicyo_revised.py
│   ├── chat_kyokan.py
│   ├── chat_normal.py
│   ├── elyza_chat.py
│   └── exp/
│       └── jsontest.py
├── intro/
│   ├── ex4_3.py
│   ├── ex5.py
│   ├── example.py
│   ├── fin.py
│   ├── intro.py
│   └── test.py
├── label/
│   ├── Llama_label.py
│   ├── Llama_label_tf.py
│   ├── elyza_label.py
│   ├── json_add.py
│   ├── json_csv.py
│   ├── label.py
│   ├── label101-200.py
│   ├── output_path.py
│   ├── prompt_builder.py
│   ├── swallow_label.py
│   └── swallow_label_split.py
├── practice/
│   ├── ch07/
│   │   ├── ex71.py
│   │   └── ex7_2.py
│   ├── ch8/
│   │   └── ch8.py
│   └── test.py
├── prompts/
│   ├── chatprompt.md
│   ├── keicyo.md
│   ├── keicyo_binary.md
│   ├── kyokan.md
│   ├── prompt.md
│   ├── seed_plan_prompt.txt
│   ├── self-disclosure.md
│   └── split/
│       ├── attribute.md
│       └── gate.md
└── test/
    ├── bertcheck.py
    ├── bertkyu.py
    ├── compare_split.py
    ├── definiton_test.yaml
    ├── elyza_test.py
    ├── eval_gold.py
    ├── fscore.py
    ├── gpt_test.py
    ├── labeltest.py
    ├── self-disclosure_15018bd.md
    ├── self-disclosure_58f00f2.md
    ├── show_split_prompt.py
    ├── swallow_label_15018bd.py
    ├── swallow_label_58f00f2.py
    └── view_dialogue.py
```

`my_custom_bert/` は `.gitignore` で除外されています。傾聴・共感チャットの実行時にはローカルに配置してください。`outputs/` も追跡対象ではなく、一部の実験用スクリプトはそこに生成したJSONファイルがあることを前提にしています。

## 自己開示ラベル付け（`elyza_label.py`）

[`label/elyza_label.py`](label/elyza_label.py) は、日本語訳したESConvの各発話に、量子化版 Llama-3-ELYZA-JP-8B（`llama-cpp-python`）で自己開示のラベルを付けるスクリプトです。

### 判定する項目

まず自己開示の有無（`self_disclosure`）を判定し、自己開示有りの発話だけ、続けて次の4属性を判定します。判定理由は、自己開示の有無を `sd_reason`、各属性を `<キー>_reason`（例：`introspection_reason`）に書かせます。

| キー | 内容 | 値 |
| --- | --- | --- |
| `actual_damage` | 実害の有無 | `"0"` 無し / `"1"` 有り |
| `introspection` | 内面性の有無 | `"0"` 表面的 / `"1"` 内面的 |
| `negative_aspects` | 否定的な側面 | `"0"` 無し / `"1"` 有り |
| `psychological_resistance` | 開示への心理的抵抗 | `"0"` 無し / `"1"` 有り |

出力のJSON Schemaで、次のことをモデルに守らせています。

- **理由を先に書かせる**：各ラベルの直前にその理由を出力させます（理由を考える前にラベルを決めてしまうのを防ぐため）。
- **自己開示無しなら属性を出力させない**：`anyOf` で2通りの形を用意し、`self_disclosure` が `"0"` ならそこで終わり、`"1"` なら4属性の理由と値を必ず出力させます。
- **発話の順番を固定する**：`prefixItems` と `const` で、1件目は1番目の発話の `turn_num`、2件目は2番目…と固定します。以前はモデルがチャンク内で発話の順番を入れ替えて出力することがありました。

保存時には、モデルの判定結果を `turn_num` で入力の発話と照合し、`speaker` と `content` を付け足します。発話の文章はモデルに生成させないため、出力トークンは増えません。

### 必要なファイル

| パス | 内容 | Git管理 |
| --- | --- | --- |
| `prompts/self-disclosure.md` | 判定用プロンプト。`{{GATE}}` と `{{DEFINITIONS}}` に定義が埋め込まれます。 | 追跡対象 |
| `definitions.yaml` | 自己開示（`gate`）と各属性（`attributes`）の定義・値・判定ルール（`rules`、任意）・例文。 | `.gitignore` で除外。ローカルに配置してください |
| `corpus/esconv-ja/ESconvja.json` | 日本語訳ESConv。各対話に `dialogue_id` と `dialog`、各発話に `turn_num`・`speaker`・`content` が必要です。 | 除外 |

判定する属性の種類と値は `definitions.yaml` から読み込み、出力のJSON Schemaも同じファイルから作ります。属性を追加・削除するときは `definitions.yaml` だけを編集すればよく、コードとプロンプトの変更は不要です。属性ごとの判定ルールは各項目の `rules`（文字列のリスト）に書きます。プロンプトでは「値」の後に「判定ルール:」として箇条書きで入ります。`definitions.yaml` からプロンプトを作る処理は [`label/prompt_builder.py`](label/prompt_builder.py) にまとめてあり、`elyza_label.py` と `swallow_label.py` の両方がこれを使います。

### 実行方法

```bash
python label/elyza_label.py                       # 既定のコーパスを使う
python label/elyza_label.py --corpus path/to.json # コーパスを指定する
```

現在は動作確認のため、先頭の1対話（`data[:1]`）だけを処理します。結果は実行ごとに新しいファイル（`outputs/elyza_label_output_1.json`, `_2.json` …、既存の最大の番号 + 1）に次の形式で保存されます。以前の結果は上書きされません。

```json
[
    {
        "dialogue_id": 1,
        "labels": [
            {"turn_num": 1, "speaker": "supporter", "content": "...", "sd_reason": "...", "self_disclosure": "0"},
            {"turn_num": 2, "speaker": "seeker", "content": "...", "sd_reason": "...", "self_disclosure": "1",
             "actual_damage_reason": "...", "actual_damage": "0",
             "introspection_reason": "...", "introspection": "1",
             "negative_aspects_reason": "...", "negative_aspects": "1",
             "psychological_resistance_reason": "...", "psychological_resistance": "0"}
        ]
    }
]
```

**未対応の点**

- 自己開示無しの発話には、今は4属性のキーが付きません。どの発話でもキーを揃えるには、保存時に属性を空の理由と `"0"` で埋める処理が必要です。
- `prompts/self-disclosure.md` はまだ `reason` という1つの欄を前提に書かれており、`sd_reason` と `<キー>_reason` の書き方を指示していません。
- 属性ごとに理由を書かせるため、以前より出力トークンが増えています。自己開示有りの発話が多いチャンクでは、`LLAMA_CHUNK_SIZE` を4程度に下げないと出力が上限で途切れる可能性があります。

### 環境変数

| 変数 | 既定値 | 内容 |
| --- | --- | --- |
| `LLAMA_MODEL_PATH` | なし | GGUFモデルのパス。未指定ならHugging Faceのキャッシュを探し、無ければダウンロードします |
| `LLAMA_N_CTX` | `8192` | コンテキスト長 |
| `LLAMA_N_BATCH` | `512` | バッチサイズ |
| `LLAMA_N_TOKENS` | `2048` | 1回の出力トークン数の上限 |
| `LLAMA_CHUNK_SIZE` | `8` | 1回のモデル呼び出しで判定する発話数 |

対話は最長120発話あり、1回で渡すとコンテキスト長を超えるため、`LLAMA_CHUNK_SIZE` 発話ずつに分けて判定します。分けたまとまり同士の文脈はモデルに渡していません。「コンテキストが足りません」や「出力がトークン上限で途切れました」というエラーが出た場合は、`LLAMA_CHUNK_SIZE` を小さくするか `LLAMA_N_CTX` を大きくしてください。

## 自己開示ラベル付け（`swallow_label.py`）

[`label/swallow_label.py`](label/swallow_label.py) は、`elyza_label.py` と同じラベル付けを [Llama 3.1 Swallow 8B Instruct v0.5](https://huggingface.co/tokyotech-llm/Llama-3.1-Swallow-8B-Instruct-v0.5) で行うスクリプトです。プロンプト（`prompts/self-disclosure.md`）、`definitions.yaml`、判定する項目、出力のJSON Schema、チャンク分割、保存形式は `elyza_label.py` と同じです。

`elyza_label.py` との違いは次のとおりです。

| 項目 | `elyza_label.py` | `swallow_label.py` |
| --- | --- | --- |
| モデル | `elyza/Llama-3-ELYZA-JP-8B-GGUF`（Q4_K_M） | 公式の重み `tokyotech-llm/Llama-3.1-Swallow-8B-Instruct-v0.5` |
| 読み込み | `llama-cpp-python` | `transformers` ＋ `bitsandbytes` で4bit（NF4）量子化 |
| 出力の制約 | `llama-cpp` の `response_format` | `xgrammar`（スキーマは同じ。件数を固定するため `minItems` と `items: false` を追加） |
| 実行環境 | CPUでも可 | NVIDIA GPU が必要（GPUサーバー silver の RTX 2080 Ti, 11GB を想定） |
| 出力先 | `outputs/elyza_label_output_<番号>.json` | `outputs/swallow_label_output_<番号>.json` |

量子化なし（fp16）では約16GBになり 2080 Ti に載らないため、4bit（VRAM 約6GB）で読み込みます。2080 Ti（Turing世代）は bfloat16 が遅いため、計算は float16 で行います。生成は貪欲法（`temperature=0` と同じ）で、毎回同じ結果になります。

2080 Ti は Flash Attention に対応していないため、transformers が GQA（K,V ヘッドを複数の Q ヘッドで共有する仕組み）用に `enable_gqa=True` を指定すると、attention がメモリを大量に使う計算方法（math）になり、長いプロンプトで VRAM が足りなくなります。そのため `transformers.integrations.sdpa_attention.use_gqa_in_sdpa` を常に `False` を返すように上書きし、省メモリの計算方法（memory efficient）を使わせています（4093トークンの入力でピーク約6.3GiB）。計算結果は同じですが、transformers の内部関数を上書きしているため、transformers を更新したときは効いているか確認してください。

### 実行方法

```bash
python label/swallow_label.py                       # data[905:1000]（dialogue_id 906〜1000）を判定する
python label/swallow_label.py --start 0 --end 15    # dialogue_id 1〜15 を判定する（添字なので dialogue_id は添字＋1）
python label/swallow_label.py --defs definitions_keyword.yaml  # 別の定義ファイルで判定する
python label/swallow_label.py --corpus path/to.json # コーパスを指定する
CUDA_VISIBLE_DEVICES=1 python label/swallow_label.py # 使うGPUを指定する（既定は0）
```

| 引数 | 既定値 | 内容 |
| --- | --- | --- |
| `--corpus` | `corpus/esconv-ja/ESconvja.json` | コーパスのパス |
| `--start`・`--end` | `905`・`1000` | `data[start:end]` の対話を判定する（コーパスの添字。dialogue_id は添字＋1）。既定値は `swallow_label_split.py` と違うので、比べるときは両方に同じ範囲を指定する |
| `--defs` | `definitions.yaml` | 定義ファイル。種類（types）から値を決める処理は無いので、`definitions_type.yaml` は `swallow_label_split.py` で使う |

初回はモデル（約16GB）を Hugging Face からダウンロードします。実行前に `python -c "import torch; print(torch.cuda.is_available())"` が `True` になることを確認してください。`False` の場合は、`nvidia-smi` に表示される CUDA Version が 12.6 以上か確認してください。

### 環境変数

| 変数 | 既定値 | 内容 |
| --- | --- | --- |
| `SWALLOW_QUANT` | `4bit` | 量子化の方法。`4bit`（約6GB）か `8bit`（約9GB） |
| `LLAMA_N_CTX` | `8192` | 入力と出力を合わせたトークン数の上限 |
| `LLAMA_N_TOKENS` | `2048` | 1回の出力トークン数の上限 |
| `LLAMA_CHUNK_SIZE` | `6` | 1回のモデル呼び出しで判定する発話数 |
| `PYTORCH_CUDA_ALLOC_CONF` | `expandable_segments:True` | VRAMの断片化を減らす設定。スクリプト内で既定値を設定します |

### 判定結果の確認（`view_dialogue.py`）

[`test/view_dialogue.py`](test/view_dialogue.py) は、`output_label_data/` にある `swallow_label*.json` の判定結果を `dialogue_id` ごとに表示するスクリプトです。各発話のラベルと理由を並べて表示します。

```bash
python test/view_dialogue.py                  # ファイルを一覧から選ぶ（Enter で一番新しいファイル）
python test/view_dialogue.py <JSONファイル>    # ファイルを直接指定する
```

`dialogue_id` を入力するとその対話を表示します。`r` でファイル選択に戻り、`q` で終了します。

## 属性ごとに分けたラベル付け（`swallow_label_split.py`）

[`label/swallow_label_split.py`](label/swallow_label_split.py) は、`swallow_label.py` と同じラベル付けを、判定する項目ごとに別のモデル呼び出しに分けて行う比較実験用のスクリプトです。`swallow_label.py` は自己開示の有無と4属性を1回の呼び出しでまとめて判定しますが、その場合、ある属性の判定ルールに書かれた言い回し（「示唆」など）が他の属性の理由にも移ることがあります。分割版では、各呼び出しのプロンプトに判定する属性の定義だけを入れます。

モデル、量子化、理由の書き方の制約は `swallow_label.py` と同じです。定義ファイルの既定は、発話の種類（types）を書いた `definitions_type.yaml` です（`--defs` で変更できます）。直前の発話（context）は自己開示の有無（gate）の判定だけに渡し、属性の判定には渡しません。

### 判定の流れ

1. **自己開示の有無（gate）**：`prompts/split/gate.md` を使い、`LLAMA_CHUNK_SIZE` 発話ずつ判定します。プロンプトには属性の定義を入れません。
2. **属性**：自己開示有り（`"1"`）の発話だけを、`prompts/split/attribute.md` を使って1発話ずつ判定します。`--attrs` で指定したグループごとに別の呼び出しになり、プロンプトにはそのグループの属性の定義だけが入ります。

既定では、自己開示有りの発話1つにつき属性の呼び出しは3回です。

| 呼び出し | プロンプトに入る定義 |
| --- | --- |
| 生活への支障 | 生活への支障だけ |
| 心理的抵抗 | 心理的抵抗だけ |
| 否定的側面＋内面性 | 否定的側面と内面性 |

| 項目 | `swallow_label.py` | `swallow_label_split.py` |
| --- | --- | --- |
| 自己開示の有無 | 4属性と同じ呼び出し | 別の呼び出し（`LLAMA_CHUNK_SIZE` 発話ずつ） |
| 属性 | 4属性をまとめて1回 | `--attrs` のグループごとに1回 |
| 属性を1回で判定する発話数 | `LLAMA_CHUNK_SIZE` 発話 | 1発話 |
| プロンプト | `prompts/self-disclosure.md` | `prompts/split/gate.md`・`prompts/split/attribute.md` |
| 出力先 | `output_label_data/swallow_label_output_<番号>.json` | `output_label_data/swallow_label_split_output_<番号>.json` |

自己開示有りの発話は対話の中で飛び飛びに現れるため、属性は1発話ずつ判定します。属性の判定は発話の中の語句だけで行い、context は渡しません（2026-12-13 まで、指示語のある発話にだけ直前の1発話を渡していました）。このため、旧版との差には「属性を分けた効果」「1発話ずつにした効果」「context を渡さない効果」が含まれます。

`definitions_type.yaml` では、gate と4属性すべてに `types` を書いています。定義ファイルの項目に `types`（発話の種類）を書くと、その項目は「理由 → 種類 → 値」の順に出力させ、値は種類から変換表で決めます。出力には `<キー>_type` と、モデル自身が出した値 `<キー>_llm` が加わります。起動時に、例（`example`）の種類と値が変換表と一致しているかを確かめ、食い違っていれば止まります。

定義・値・判定ルール・例文は `definitions.yaml` から読み込みます（`prompt_builder.py` の `render_item` を使用）。理由の書き方の制約は `prompts/split/*.md` に直接書いているため、`prompts/self-disclosure.md` の制約を変えたときは、こちらにも同じ変更が必要です。

出力の形式（キー名を含む）は `swallow_label.py` と同じなので、`test/view_dialogue.py` で表示できます。`--attrs` で指定しなかった属性のキーは出力されません。

### 実行方法

```bash
python label/swallow_label_split.py                          # data[0:350]（dialogue_id 1〜350）を判定する
python label/swallow_label_split.py --start 350 --end 700    # dialogue_id 351〜700 を判定する（添字なので dialogue_id は添字＋1）
python label/swallow_label_split.py --defs definitions.yaml   # types の無い定義ファイルで判定する
python label/swallow_label_split.py --attrs Disruption_life,psychological_resistance  # 2属性だけ判定する
```

| 引数 | 既定値 | 内容 |
| --- | --- | --- |
| `--corpus` | `corpus/esconv-ja/ESconvja.json` | コーパスのパス |
| `--start`・`--end` | `0`・`350` | `data[start:end]` の対話を判定する（コーパスの添字。dialogue_id は添字＋1）。範囲ごとにスクリプトを複製せず、この引数で指定する |
| `--defs` | `definitions_type.yaml` | 定義ファイル |
| `--attrs` | `Disruption_life,psychological_resistance,negative_aspects+introspection` | 判定する属性の `key`。カンマで区切ると別の呼び出し、`+` でつなぐと同じ呼び出しでまとめて判定する |

環境変数（`SWALLOW_QUANT`・`LLAMA_N_CTX`・`LLAMA_N_TOKENS`・`LLAMA_CHUNK_SIZE`・`LLAMA_CONTEXT_MAX`）は `swallow_label.py` と同じです。`LLAMA_CHUNK_SIZE` は自己開示の有無の判定だけに使います。

実行の最後に、段階ごと（gate と属性のグループごと）の呼び出し回数・所要時間・出力トークン数を表示します。

### プロンプトと定義ファイルの確認（`show_split_prompt.py`）

[`test/show_split_prompt.py`](test/show_split_prompt.py) は、`prompts/split/gate.md`・`prompts/split/attribute.md` の `{{項目}}` に何が入るかを、モデルや GPU を使わずに表示します。表示の前に、`swallow_label_split.py` の起動時と同じ確認（types と例の種類・値の食い違い）を行い、誤りがあれば一覧を出して止まります。定義ファイルを直したら、silver で実行する前にこれで確かめてください。

```bash
python test/show_split_prompt.py                 # 各 {{項目}} の中身を表示
python test/show_split_prompt.py --full          # 埋め込んだ後のプロンプト全文も表示
python test/show_split_prompt.py --only attr     # attribute.md だけ（gate で gate.md だけ）
```

### 旧版との比較（`compare_split.py`）

[`test/compare_split.py`](test/compare_split.py) は、`swallow_label.py` と `swallow_label_split.py` の出力を、共通の `dialogue_id` について比べるスクリプトです。

```bash
python test/compare_split.py <swallow_label.py の出力> <swallow_label_split.py の出力> [属性キー ...]
```

属性ごとに次の項目を表示します。属性キーを省略すると4属性すべてを比べます。

- 理由に解釈表現（「示唆」「読み取れ」「ほのめか」）が含まれる割合
- 理由に『』の引用が含まれる割合と、「該当する語句なし」で始まる割合
- 隣り合う発話で理由が完全に一致する割合（前の発話の理由のコピー）
- ラベルの分布、両方で判定した発話のラベル一致率、混同表

自己開示の有無については、両方の出力での「有り」の件数と一致率を表示します。プロンプトの違いが結果に混ざらないように、比べる `swallow_label.py` の出力は、同じ `definitions.yaml` とプロンプトで同じ対話を判定したものを使ってください。

### 正解ラベルとの評価（`eval_gold.py`）

[`test/eval_gold.py`](test/eval_gold.py) は、正解ラベル `docs/exp/ESconvja_gold_sample150.json`（150対話、固定）と判定結果を比べ、ラベルごとの一致率・F1 を出すスクリプトです。正解ラベルのファイルは `docs/` ごと `.gitignore` で除外されているので、ローカルに置いてください。

```bash
python test/eval_gold.py                      # output_label_data/・output_label_data/test/ の一覧から選ぶ（「3 6」のように空白区切りで複数選べる）
python test/eval_gold.py <JSON> [<JSON> ...]  # ファイルを直接指定する
```

評価が終わると `r でファイル選択に戻る, q で終了:` と表示されます。`r` でファイル選択の画面に戻り、続けて別のファイルを評価できます。ファイル選択の画面では `q` で終了します。

- 正解と判定結果は `(dialogue_id, turn_num)` で対応させます。複数のファイルを選ぶと、まとめて1つの判定結果として評価します（範囲ごとに分かれた出力を合わせて評価できます）。
- 比べるのは、正解と判定結果の両方に値がある発話だけです。正解のラベルが `""` の発話は対象外です。正解には属性の値があるのに判定結果に無い発話も対象外にし、件数を表示します。
- `self_disclosure` と4属性のそれぞれについて、比較数・一致数・一致率・混同行列（行が正解、列が判定結果）・クラスごとの Precision / Recall / F1・macro F1 を表示します。値は 0/1/2 のまま評価します。macro F1 は、正解に出てくるクラスの F1 の平均です。
- types で判定した出力（`swallow_label_split.py`）は、種類から決めた値（`self_disclosure` など）に加えて、モデル自身の値（`self_disclosure_llm` など）も同じ正解ラベルと比べ、`<キー>_llm` の行として表示・保存します。

実行のたびに、結果を `output_label_data/eval/` に保存します（`output_label_data/` は追跡対象外）。ファイル選択の一覧に出るのは `output_label_data/` の直下と `test/` だけなので、評価結果が判定結果と混ざることはありません。

| ファイル | 内容 |
| --- | --- |
| `summary.csv` | まとめ。1ラベル1行で追記していく（BOM 付き UTF-8 なので Excel でそのまま開ける） |
| `class_details.csv` | 混同行列とクラスごとの Precision / Recall / F1。1行が「1ラベルの1正解クラス」で、混同行列の1行（`出力0`〜`出力2` の件数）とそのクラスの指標を並べて追記していく |
| `<出力ファイル名>_<日時>.json` | 詳細。混同行列とクラスごとの Precision / Recall / F1 |
| `<出力ファイル名>_<日時>_mismatches.json` | 正解と判定結果が食い違った発話の一覧。ラベルごと・「正解→判定結果」のパターンごとに、発話と判定結果の理由を並べる |

## 過去のプロンプトの再現（工夫前・禁止指示の追加）

プロンプトの工夫の効果を比べるため、過去のプロンプトと定義ファイルを今のモデル（Swallow）で動かせるようにしたファイルを `test/` にまとめています。どちらも `swallow_label.py` をもとにしています。

| 条件 | プログラム | プロンプト | 定義ファイル |
| --- | --- | --- | --- |
| 工夫前（定義と例だけ） | `test/swallow_label_58f00f2.py` | `test/self-disclosure_58f00f2.md`（コミット `58f00f2`） | `test/definiton_test.yaml` |
| 禁止指示の追加 | `test/swallow_label_15018bd.py` | `test/self-disclosure_15018bd.md`（コミット `15018bd`） | `test/definiton_test.yaml` |

- `test/definiton_test.yaml` は、`definitions.yaml` を初めてコミットした `3a6d225` の版です（定義と例だけで、判定ルール `rules` は無い）。当時からの変更は、生活への支障のキー名を `actual_damage` から `Disruption_life` に変えたことだけです。
- 2つのプロンプトの違いは、`15018bd` で追加した「『自己開示の定義に該当するため』といった理由にはするな」という禁止指示と、理由の書き方の指示1行だけです。プログラムの違いはプロンプトのファイルと出力先だけです。
- 定義の埋め込みは当時の形（定義 → 値 → 例）で、例は「発話 → 値」だけを入れ、例の理由と判定ルールは入れません。
- 理由は `reason` の1つだけで、自己開示と4属性の値をすべて出力させます（自己開示無しのときに4属性を `"0"` にするのは、プロンプトの指示だけです）。
- `swallow_label_split.py` の属性の判定と条件をそろえるため、1回の呼び出しで1発話だけを判定し、context（前の発話）は渡しません。自己開示の有無も同じ呼び出しで判定するので、自己開示の有無だけは split（6発話ずつ・context あり）と条件が違います。
- GPU（CUDA）が必要です。出力先は `output_label_data/swallow_label_58f00f2_output_<番号>.json`・`swallow_label_15018bd_output_<番号>.json` です。

```bash
python test/swallow_label_58f00f2.py --start 0 --end 350    # 工夫前（dialogue_id 1〜350）
python test/swallow_label_15018bd.py --start 0 --end 350    # 禁止指示の追加
python test/swallow_label_15018bd.py --defs definitions.yaml   # 別の定義ファイルで動かす（rules と例の理由は入らない）
```

## 傾聴チャットの起動

依存ライブラリは、先に[セットアップ](#セットアップ)の手順でインストールしておきます。

OpenAI APIキーを環境変数 `OPENAI_API_KEY` に設定します。`.env` を使う場合の書式は次のとおりです。修正版は現在 `dialogues/.env` を明示的に読み込むため、リポジトリ直下の `.env` を使うには読み込みパスの調整が必要です。\
※キーをGitに登録しないでください。

```dotenv
OPENAI_API_KEY=your_api_key_here
```

修正版の現在の `BASE_DIR` は `dialogues/` を指しています。このため、プロンプトは `dialogues/prompts/keicyo_binary.md`、モデルは `dialogues/my_custom_bert/` を探します。リポジトリ直下の `prompts/` と `my_custom_bert/` を使うには、コード内の参照先をリポジトリ直下に合わせる必要があります。カレントディレクトリの変更だけでは解消しません。

参照先を調整した後、リポジトリ直下で次のコマンドを実行します。

```bash
python dialogues/chat_keicyo_revised.py
```

`User:` に日本語で入力すると返答が表示されます。`exit` で終了します。修正版はスクリプトの配置場所を基準にプロンプトとBERTモデルを探します。元の `chat_keicyo.py` と `chat_kyokan.py` は相対パスを使うため、リポジトリ直下から実行してください。

共感対話を試す場合は、同じ環境で次を実行します。

```bash
python dialogues/chat_kyokan.py
```

## `chat_keicyo_revised.py` の関数

### `classify_disclosure(text, tokenizer, model)`

入力した発話 `text` の自己開示を判定する関数です。起動時に読み込んだトークナイザーとBERTモデルを受け取り、次の順で処理します。

1. 発話をBERT用のトークンに変換します。モデルの最大入力長を超える場合は、分類に使う部分だけを切り詰めます。
2. 学習済みモデルで推論し、2クラスの出力を確率に変換します。
3. クラス1の確率が `THRESHOLD`（現在は0.7）以上なら「自己開示有り」、クラス0が0.7以上なら「自己開示無し」、どちらも満たさなければ「自己開示不明」という文字列を返します。

クラス1を「有り」とする対応は既存の確認用コードに合わせたものです。学習時のラベル定義が分かる場合は照合してください。

### `chatbot()`

対話全体を進める関数です。まず `.env` または環境変数からAPIキーを読み、応答用プロンプト、BERTモデル、トークナイザー、OpenAIクライアントを準備します。モデルが2クラスでない場合は会話を開始しません。

会話中は入力を受け取るたびに `classify_disclosure()` を呼び、判定結果をプロンプトへ加えます。過去の会話と今回の入力をAPIへ送り、返答を表示します。返答が得られた場合だけ今回のやり取りを履歴に保存し、履歴は直近10往復に保ちます。APIエラーや空の返答があった場合は、その入力を履歴に追加せず次の入力を待ちます。

空白だけの入力は無視します。`exit`、Ctrl+D、Ctrl+C で会話を終了します。この関数自体は返答文字列を返さず、ターミナルへの入出力を行います。

ファイル末尾の `if __name__ == "__main__":` は関数ではなく、`python dialogues/chat_keicyo_revised.py` で直接実行したときに `chatbot()` を起動するための条件です。

## ローカルLLM（Ollama）

今後のローカルLLM利用に向けて、`requirements.txt` にPythonクライアントの `ollama` を含めています。既存のELYZA用スクリプトは `llama-cpp-python` を使用しており、Ollamaとの連携はまだ実装していません。

Ollamaを利用するには、Pythonライブラリに加えてOllama本体を別途インストール・起動し、使用するモデルを `ollama pull <モデル名>` で取得します。詳しくは[Ollama Pythonライブラリの公式手順](https://github.com/ollama/ollama-python#prerequisites)を参照してください。

## 開発環境とデータセット

元の開発環境は Python 3.13.5、NumPy 2.4.6、Ubuntu 24.04.1 LTS です。

現在のラベル付け（`elyza_label.py`・`swallow_label.py`）には、[ESConv（Emotional Support Conversation）](https://github.com/thu-coai/Emotional-Support-Conversation)（Liu et al., 2021）の発話を日本語に翻訳したコーパス（全1,300対話を翻訳）を使っています。ESConv のライセンスは [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) で、学術研究目的に限って利用できます。コーパスはこのリポジトリには含めていません。

以前は[日本語日常対話コーパス（Japanese-Daily-Dialogue）](https://github.com/jqk09a/japanese-daily-dialogue)を使っていました。`label/label.py`・`label/label101-200.py`・`label/Llama_label.py`・`label/json_csv.py`・`test/` などの古いスクリプトは、まだこのコーパス（`japanese-daily-dialogue/data/topic1.json`）を読み込みます。

## 変更履歴

- 2026-12-20
  - `definitions_type.yaml`（version `2026-12-20-type-proto3`）：否定的側面と内面性にも types（発話の種類）を追加し、gate と4属性すべてを種類から判定するようにしました。値が `"0"` の種類を先に並べ、種類の境界を示す自作の例を追加しました。実際のモデルでの判定は未確認です。
  - `definitions.yaml`・`definitions_keyword.yaml`・`definitions_type.yaml`：否定的側面の「新しい関係というわけじゃないんです」の例を、コーパスの文に合わせて直し（「親しい」は写し間違い）、値を正解ラベルに合わせて `"2"` から `"0"` に変更しました。
  - `prompts/split/attribute.md`：「すでに自己開示有りと判定されている」の説明を削除し、当てはまることが発話に書かれていない場合は `"0"` にすること、推測だけを根拠に `"1"` にしないことを制約に追加しました。
  - `test/eval_gold.py`：混同行列とクラスごとの Precision / Recall / F1 を `class_details.csv` にも追記するようにしました。
- 2026-12-17
  - 正解ラベル（`docs/exp/ESconvja_gold_sample150.json`）と判定結果を比べる `test/eval_gold.py` を追加しました。ラベルごとの一致率・混同行列・F1・macro F1 を表示し、まとめ・詳細・食い違った発話の一覧を `output_label_data/eval/` に保存します。
- 2026-12-15
  - `swallow_label.py`：`--defs`（定義ファイル）と `--start`・`--end`（判定する対話の範囲）を追加しました。既定値はこれまでコードに書いていた値（`definitions.yaml`、`905`・`1000`）と同じです。実行の最初に定義ファイルと範囲を表示します。
- 2026-12-14
  - 過去のプロンプトを再現する `test/swallow_label_58f00f2.py`（工夫前）と `test/swallow_label_15018bd.py`（禁止指示の追加）、そのプロンプト `test/self-disclosure_58f00f2.md`・`test/self-disclosure_15018bd.md`、定義と例だけの定義ファイル `test/definiton_test.yaml` を追加しました。実際のモデルでの判定は未確認です。
- 2026-12-13
  - `swallow_label_split.py`：属性の判定に context（直前の発話）を渡さないようにしました。指示語が同じ発話の中を指している場合にも直前の発話が渡され、理由が発話外の文を根拠にする誤りが出ていたためです。`prompts/split/attribute.md` から context の説明とルールを削除しました。
  - `definitions_type.yaml`（version `2026-12-13-type-proto2`）：gate に「他者のこと」type と共感の例、生活への支障・心理的抵抗に「推測・予想だけ」type と肯定形のルールを追加しました。心理的抵抗の「その他の抵抗」のルールを type の値と矛盾しない形に直し、起動時に止まる原因だった例の type の表記揺れと値の誤りを修正しました。否定的側面のルールから「直前の文脈」を削除しました。
  - `test/show_split_prompt.py` を追加しました。プロンプトの中身の表示と、定義ファイルの types と例の食い違いの確認を、GPU なしで行えます。
  - 範囲だけを変えた複製 `label/swallow_label_split_2.py` を削除しました（範囲は `--start`・`--end` で指定します）。`swallow_label_split.py` の `--start`・`--end` の既定値を `0`・`350` に変更しました。
- 2026-12-08
  - 属性ごとに呼び出しを分けて判定する `label/swallow_label_split.py` と、そのプロンプト `prompts/split/gate.md`・`prompts/split/attribute.md`、旧版と比べる `test/compare_split.py` を追加しました。実際のモデルでの判定は未確認です。
  - `test/view_dialogue.py` で、`dialogue_id` の入力中に `r` を押すとファイル選択に戻れるようにしました。ファイル選択でも `q` で終了できます。
- 2026-12-05
  - READMEの冒頭に「セットアップ」を設け、uvで `requirements.txt` をインストール・実行する手順と、pipでの手順をまとめました（以前は「傾聴チャットの起動」の中にありました）。
  - `.python-version` を追加し、uvで使うPythonのバージョンを3.13に固定しました。`.python-version` が無い環境（`git pull` 前のsilverなど）での指定方法も記載しました。
- 2026-12-01
  - `definitions.yaml` の各項目に判定ルール `rules`（文字列のリスト）を書けるようにしました。プロンプトでは「値」の後に「判定ルール:」として入ります。定義文に混ざっていたルールを `rules` に移しました。
  - `definitions.yaml` からプロンプトを作る処理を `label/prompt_builder.py` にまとめ、`elyza_label.py` と `swallow_label.py` の両方で使うようにしました。
  - 生活への支障・否定的側面・内面性の判定ルールを追加・具体化し、プロンプトに「原因は発話内か直前の文脈のみで判定する」制約を追加しました。
  - 判定結果を実行ごとに番号付きの新しいファイル（`outputs/<モデル>_label_output_<番号>.json`）に保存するようにしました（`label/output_path.py`）。以前の `*_output_test.json` は上書きされなくなりました。
  - 実行中の表示を、メッセージ全体から入力（user）だけに変更しました。
  - `swallow_label.py`：VRAM不足の対策として、`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` の設定と、GQA 用の `enable_gqa=True` を使わせない上書きを追加しました。`LLAMA_CHUNK_SIZE` の既定値を8から6に変更しました。
  - `elyza_label.py`：`LLAMA_N_CTX` の既定値を4096から8192に変更しました。
  - 「開発環境とデータセット」を、使用コーパスを日本語日常対話コーパスから日本語訳ESConvに変更したことに合わせて更新しました。
- 2026-11-30（`swallow_label.py`）
  - `swallow_label.py` を追加しました。GPUのない環境で、Swallow のトークナイザーとランダム重みの小さなモデルを使って処理の流れだけを確認済みです。実際のモデルでの判定は未確認です。
- 2026-11-26（`elyza_label.py`）
  - 保存する判定結果に、入力の `speaker` と `content` を付け足すようにしました。
  - モデルがチャンク内で発話の順番を入れ替えると、判定結果と発話がずれる不具合を修正しました（スキーマで `turn_num` の順番を固定し、`turn_num` で照合）。
  - 判定理由を `reason` の1つから、`sd_reason` と属性ごとの `<キー>_reason` に分けました。自己開示無しの発話では属性を出力させません。
  - コミット `58f00f2` の `zip`（位置どおりの組み合わせ）版で作った出力（2026-11-26 19:13 のものを含む）は、判定結果と発話がずれている可能性があるため、作り直してください。
  - プロンプトに、具体的な判定理由を書かせる指示を追加しました。
- 2026-11-23（`elyza_label.py`）
  - グループゼミでの議論を受け、属性「開示内容の深さ（`depth`）」を廃止しました。判定する属性は5つから4つになりました。
  - `{{GATE}}` と `{{DEFINITIONS}}` に `definitions.yaml` の内容を埋め込む処理を実装しました。
  - 出力のJSON Schemaを `definitions.yaml` から作るようにしました（`required` に誤って `"string"` と書かれていた不具合も解消）。
  - 長い対話を `LLAMA_CHUNK_SIZE` 発話ずつに分けて判定し、出力トークンの上限を入力の長さから計算するようにしました。
  - コーパスの参照先を `corpus/esconv-ja/ESconvja.json` に変更し、`dialog` と `dialogue_id` を読むよう修正しました。
  - 保存形式を、対話ごとに `dialogue_id` と `labels` を持つ形に変更しました。
  - プロンプト内の自己開示を5段階とする記述を削除し、属性の数を書かない表現に変更しました。
  - `label/Llama_label_tf.py` は以前のスクリプトで、`depth` を含む属性をコード内に直接書いているため、この変更には対応していません。
