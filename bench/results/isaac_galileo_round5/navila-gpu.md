## 原因

- 過去の Slurm 7566 では、Accelerate が LLM の一部を CPU へ退避した後、RVLN が複合モデル全体に `.to(cuda)` を実行し、退避用の meta テンソルに対する `NotImplementedError: Cannot copy out of meta tensor; no data!` で停止していました。
- 7606 は CPU 退避のフックを保つと生成まで進みましたが、`ValueError: unrecognized NaVILA action: ''` でした。ベンチで共有していた OpenVLA-OFT の Transformers 4.40.1 フォークは SDPA の因果マスクを無効にします。50 cm 廊下写真の CPU 診断では、同じ指示・`llama_3`・8 フレーム・greedy 生成で、FP16 の既定経路は単独 EOS (`128001`、logits `128259/128259` が有限)、FP16 の eager は `The next action is move forward 75 cm.` を生成しました。BF16 化やチェックポイントのチャットテンプレートに替えるだけでは空応答は残りました。

## 修正

- 上流の自動配置と Accelerate のフックを保持します。LLM は指定 GPU と CPU に配置し、視覚モデルと生成用に GPU の空き容量を残します。
- 自己回帰生成に因果マスクを使うよう `attn_implementation="eager"` を明示します。上流と同じプロンプト・黒フレーム補完・停止条件は維持し、空や不正な出力を移動に変換しません。
- CPU 回帰テストでロード引数、配置の保持、空・曖昧・範囲外の行動拒否、75 cm の行動変換を確認します。

## 検証

- ローカル: NaVILA 14 件、bench 131 成功・8 スキップ（サブテスト 3 成功）、Ruff lint/format、flake8 E501、`tools/japanese_source_check.py src` とそのユニットテスト成功。
- 実チェックポイントの CPU 診断 (pve4、FP16/eager、各画像 1 回): RaspiCat 廊下・50 cm スマホ写真とも `The next action is move forward 75 cm.`、Galileo K2-1 / K2-2 / K2-3 はすべて `The next action is turn left 45 degree.`。5/5 がパース成功、64.90–65.85 秒/回（CPU のみ）。


### GPU 実測（Slurm #7675）

- 重み: `a8cheng/navila-llama3-8b-8f@b2294e96581454468d6b94f38201f4f965ef48b7`。
- RTX 5070 Ti（pve2ubuntu）、torch.float16、8 フレーム、`eager`、Accelerate 自動配置。ロード 73.44 秒。
- 5 画像 × 5 回 = 25/25 パース成功。各回で履歴をクリアした greedy 推論で、独立な走行ではありません。
- 推論中央値 4.215 秒（範囲 4.098–6.685 秒）、同期後の壁時計中央値 4.216 秒。
- PyTorch GPU メモリのピークは allocated 14.383 GiB、reserved 14.592 GiB（ロードを含む）。

| 入力 | パース結果と生応答（回数） | 推論中央値（秒） |
| --- | --- | ---: |
| `robot_source.jpg` | `forward 75 cm`: `The next action is move forward 75 cm.` ×5 | 4.236 |
| `50_orig.jpg` | `forward 75 cm`: `The next action is move forward 75 cm.` ×5 | 4.232 |
| `K2-1.png` | `turn left 45 deg`: `The next action is turn left 45 degree.` ×5 | 4.193 |
| `K2-2.png` | `turn left 45 deg`: `The next action is turn left 45 degree.` ×5 | 4.141 |
| `K2-3.png` | `turn left 45 deg`: `The next action is turn left 45 degree.` ×5 | 4.226 |

この試験は単画像の入力検証です。閉ループ成績は別計測です。
