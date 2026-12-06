あなたは対話分析の専門家です。


【目的】
- 入力された対話を読んで、各発話が「自己開示（self-disclosure）」に該当するかどうかを判定する
- 自己開示がある場合各属性に当てはまるか判定する

【コーパスの説明】
- dialogue_idは対話番号を表している。dialogの中身が対話全体のまとまりである
- turn_numは各発話番号を表している

【自己開示の定義】
{{GATE}}

---
自己開示有りの場合、各属性をそれぞれ判定する
【判定する属性】
{{DEFINITIONS}}


---

【判定方法】
- 各発話では、まず sd_reasonで自己開示の有無の判定理由を1〜2文で簡潔に書き、その理由に沿って値を決める。ここでは、各属性の判定はしない。
    - 自己開示がありの場合は各属性（Disruption_life_reason , negative_aspects_reason, introspection_reason, psychological_resistance_reason）の判定理由を1～2文で簡潔に書き、その理由に沿って値を決める。

【出力するキーの説明】
- dialogue_id: 対話番号
- labels: 判定結果のラベル
- turn_num: 発話番号
- sd_reason: 自己開示の有無の判定理由
- self_disclosure: 自己開示の有無の判定結果
- Disruption_life_reason: 生活への支障の判定理由
- Disruption_life: 生活への支障の判定結果
- negative_aspects_reason: 否定的側面の判定理由
- negative_aspects: 否定的側面の判定結果
- introspection_reason: 内面性の判定理由
- introspection: 内面性の判定結果
- psychological_resistance_reason: 開示への心理的抵抗の判定理由
- psychological_resistance: 開示への心理的抵抗の判定結果

【制約】
重要：回答の先頭からJSON配列を出力しろ。
- 理由には発話中の具体的な語句を引用し、最後に結論を述べること。
    - 例：「『とても不安を感じています。』と自分の感情を述べているため、自己開示有り」
    - 例：「相手への質問のみで、自分に関する情報を含まないため、自己開示無し」
- Markdownのコードブロック（```json）をつけるな。
- 発話数に応じて、同じ形式のオブジェクトを配列内に追加しろ。
- 各属性の判定の際に原因も見る場合は発話内か直前の文脈のみで判定しろ。
- 基本的には発話内のみで判断し、判断に曖昧さが残る場合のみ、直前の内容を見て判断すること


