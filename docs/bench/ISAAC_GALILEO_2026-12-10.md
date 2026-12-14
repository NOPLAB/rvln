# usim Isaac 閉ループ計測 — corridor c01 / Galileo

> **後日の監査で修正:** 以下の集計値は旧条件・旧採点です。 [75 件の監査](ISAAC_GALILEO_AUDIT_2026-12-11.md)で異常 5 件を除外しました。 現行の数値は[再集計表](../../bench/results/isaac_galileo_2026-12-10/summary.md)を参照してください。

実測・採点済み 75 試行。**n=0 は未計測**であり、失敗率 100% を意味しない。
RVLN の初回比較は `c5ab20baa65a51f9390886f5b60cb91ee8e60d8f` ベース、
usim は `31b09acc00e65ae40d2cee7945d78621eac1593a`。

## モデル × シーンの結果

| モデル | シーン | n | SR | SPL | 経路 m | 最終距離 m | 衝突/走行 | 生 contact/走行 | 推論 ms | Timeout |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NaVIDA | corridor | 3 | 0.000 | 0.000 | 0.833 | 2.494 | 1.333 | 1.333 | 435.780 | 3 |
| NaVIDA | galileo | 12 | 0.000 | 0.000 | 0.537 | 2.915 | — | 4.167 | 419.839 | 6 |
| CMA_PM_DA_Aug | corridor | 3 | 0.000 | 0.000 | 0.740 | 2.048 | 0.000 | 0.000 | 31.631 | 3 |
| CMA_PM_DA_Aug | galileo | 12 | 0.000 | 0.000 | 0.271 | 3.233 | — | 4.000 | 11.226 | 2 |
| OmniVLA-edge | corridor | 3 | 0.000 | 0.000 | 3.178 | 1.104 | 0.000 | 0.000 | 21.565 | 3 |
| OmniVLA-edge | galileo | 12 | 0.417 | 0.390 | 2.490 | 0.840 | — | 4.000 | 17.908 | 7 |
| OmniVLA-original | corridor | 3 | 0.000 | 0.000 | 3.408 | 2.842 | 0.000 | 0.000 | 164.992 | 3 |
| OmniVLA-original | galileo | 12 | 0.333 | 0.295 | 2.293 | 1.085 | — | 3.917 | 131.430 | 8 |
| AsyncVLA | corridor | 3 | 0.000 | 0.000 | 2.802 | 2.098 | 0.000 | 0.000 | 154.221 | 3 |
| AsyncVLA | galileo | 12 | 0.333 | 0.313 | 2.272 | 1.049 | — | 4.083 | 147.808 | 8 |
| NaVILA | corridor | 0 | — | — | — | — | — | — | — | — |
| NaVILA | galileo | 0 | — | — | — | — | — | — | — | — |
| MoVLA Stage A | corridor | 0 | — | — | — | — | — | — | — | — |
| MoVLA Stage A | galileo | 0 | — | — | — | — | — | — | — | — |

c01 は各モデル最大 n=3、Galileo は g01–g04 の各エピソード最大 n=3（シーン全体で n=12）。
未完了・未起動は SR/SPL に算入しない。
試行別のシード・アクション数・停止理由・推論 ms は
[summary.json](../../bench/results/isaac_galileo_2026-12-10/summary.json) を参照。

## 条件と指標

- c01 は既存の `pilot.json`（ゴール半径 0.3 m、最短距離 2.05 m）。Galileo は [`galileo.json`](../../bench/episodes/galileo.json) の g01–g04（半径 0.5 m）。地図の空き閾値を適用、不明セルを占有扱い、障害物を 0.3 m 膨張し、斜めの角抜けを禁止した 8 近傍 A* でゴール領域までの距離を求めた。各設定が通路の中心付近にあり、記録軌跡との差が最大 0.28 m 未満であることを地図で確認した。g01/g04 は同じ通路の異なる向きで、独立な地形ではない。
- Isaac Sim 6.1.0（pve2ubuntu RTX 5070 Ti）、NaVIDA/CMA の推論は pve4ubuntu RTX 4080（Slurm 7507 とその step）。Docker は `--network none`、Fast DDS は 64 MiB SHM プロファイル、ROS ドメインを分離。Isaac の 640×480 D435 相当カメラ、地上真値 pose、`cmd_vel` を使い、実機・共有 ROS グラフには接続しない。
- NaVIDA は問い合わせごとに予測列の先頭 1 トークンのみを物理実行し、静止後の新しい画像で再推論する。10月の実機用キュー実行器や9月の Gazebo の controller と同一ではない。CMA は同時刻の RGB-D をモデルの入力サイズに変換して使う転移試験で、R2R のカメラ位置・視野・成功半径ではない。
- 最終位置がゴール領域内なら成功。SPL = 成功 × 最短距離 / max(最短距離, 実測経路長)。衝突は usim の障害物接触開始回数。Galileo は床と壁等を単一メッシュで持つため、接触数と障害物衝突数を区別し、後者は未判定とした。位置・コマンドは各試行の `pose.csv` / `cmd.csv` を保存。レイテンシーはモデル内計時の全アクション平均で、起動・伝送・動作時間を含まない。
- 両 OmniVLA と AsyncVLA は言語ゴールを選べるため、今回の言語条件にゴール画像は不要。他モダリティを評価する場合は `run_isaac_closed_loop.py --capture-goal` で同じカメラを使う。ゴール画像データはコミットしない。

## 9月の c01 との比較（参考）

9月の [Gazebo 結果](../../bench/results/live_contacts_spl_2026-09-25.json) では c01 の SPL は AsyncVLA 0.977、OmniVLA-edge 0.971、NaVILA 0.944、OmniVLA-original・MoVLA・NaVIDA は 0。9月の [Isaac OmniVLA-edge](../../bench/results/isaac_omnivla_edge_c01_2026-09-29/slurm-2977.json) は Slurm 2977 でタイムアウト、経路 1.139 m、最終距離 1.312 m、接触 0。エピソードの指示とゴールは同じだが、カメラ・速度制限・制御周期・停止判定は異なり、差をモデル性能の変化とは解釈できない。


## チェックポイントと実行可否

| モデル | 重みの出典・固定 revision | ライセンス | 状態 |
| --- | --- | --- | --- |
| NaVIDA | [waynechu/NaVIDA](https://huggingface.co/waynechu/NaVIDA/tree/cd8a707a3713c8243355467808579752ef958488) `cd8a707a3713c8243355467808579752ef958488`（両 shard の SHA-256 照合） | Apache-2.0 | 閉ループ確認 |
| CMA | [VLN-CE 公開重み](https://github.com/jacobkrantz/VLN-CE/blob/master/vlnce_baselines/config/r2r_baselines/README.md#pretrained-models) `sha256:06278fdbb52ad8c453b404dacb079fb353252056314b1c567a381df77e6827a3` | コード MIT、重み個別表記未確認 | 閉ループ確認 |
| OmniVLA-edge | [NHirose/omnivla-edge](https://huggingface.co/NHirose/omnivla-edge/tree/b1361b7e24f101edea795a98b00a826b61a97394) `b1361b7e24f101edea795a98b00a826b61a97394`（重みの SHA-256 照合） | MIT | 閉ループ確認 |
| AsyncVLA | [NHirose/AsyncVLA_release](https://huggingface.co/NHirose/AsyncVLA_release/tree/de7a16cbbad8865a839cb34fde067d656f4f4b44) `de7a16cbbad8865a839cb34fde067d656f4f4b44` | HF は MIT、基盤は Llama 2 Community License | ダウンロード・スモーク完了、閉ループは投入済み |
| OmniVLA-original | [NHirose/omnivla-original](https://huggingface.co/NHirose/omnivla-original/tree/e36a84d4923c041149d441f93f3bdb7092bb5f07) `e36a84d4923c041149d441f93f3bdb7092bb5f07` | HF は MIT、基盤は Llama 2 Community License | スモーク完了、c01 seed 0 閉ループ確認 |
| NaVILA | [a8cheng/navila-llama3-8b-8f](https://huggingface.co/a8cheng/navila-llama3-8b-8f/tree/b2294e96581454468d6b94f38201f4f965ef48b7) `b2294e96581454468d6b94f38201f4f965ef48b7` | HF の重みに個別表記なし、基盤は Meta Llama 3 Community License、コードのみ Apache-2.0 | ダウンロード完了、閉ループ未計測 |
| MoVLA Stage A | MoVLA submodule `0708ce756947759778bc8ac5151983e147326001`、対象は LFM `stage_a_v9b/checkpoint.pt` | 重み不明 | 未発見・実行不可 |

3 件の公式スナップショットは `/mnt/workspace/nop/models/` 配下に保存し、固定 revision の `hf download --dry-run` で欠落 0 を確認した。MBRA は依存コードであり、独立ポリシーではない。MoVLA は旧パス・移行先・作業領域・対象 NAS・作業履歴を検索。対象候補の `statx: No such file or directory` を確認した。10 月の Qwen3-VL 重みは数ステップのスモークで、RVLN の LFM Stage A アダプタと同一ではないため代用していない。

## 反復と制約

- 初回 seed 0: Isaac 7514–7528、ワーカー 7507/7529。7514 の c01 だけは、7509 の同一指示の履歴が初期条件に残った可能性がある。
- CMA の c01 seed 1（7532）は `TimeoutError('primitive motion deadline or stale ground-truth pose')` で exit 1。走行計測は保存されたため、有効なタイムアウト試行として算入。ノードのジョブ終了ステータスと成功率は別指標。
- 反復 seed 1/2: Isaac 7531–7560（pve2ubuntu / RTX 5070 Ti）、ワーカー 7530/7586（pve4ubuntu / RTX 4080）。投入済みでも収録未完了なら採点外。各エピソードの実測 seed は JSON の `scored_episode_seeds` を参照。
- NaVIDA は seed がサンプリングを制御する。CMA と OmniVLA-edge は決定的ポリシーで、seed 1/2 は同一の初期条件からシミュレータを再実行する（観測・物理のばらつきはあり得る）。
- OmniVLA-edge は `WaypointPD` にメートル単位の予測列を渡す。0.5 sim 秒ごとに再推論し、速度 0.2 m/s、角速度 0.45 rad/s 以下。停止トークンがないためゴール半径到達で評価器が打ち切る。
- pve1 は `Gres=gpu:2`（機種指定なし）で、既存 `vi-fix-*` を優先。5090 用スモーク 7561–7563 は機種チェック付きで待機。現行 RVLN アダプタでは 8/4 bit に切り替えず、量子化による代用なし。
- OmniVLA-original: 非量子化 BF16 の保存画像スモーク 7565（RTX 5070 Ti）で (8, 4) の waypoint を確認。Isaac 7570–7584、モデル枠 7569/7604（RTX 4080）。
- AsyncVLA: 7564 は `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 72.00 MiB.`（RTX 5070 Ti、15.51 GiB）。7568 は推論に未使用の L1 action head のみ CPU へ移動、CUDA expandable segments を有効化。BF16 の cloud (8, 1024) と、RVLN の CPU edge adapter が返す 8 waypoints を確認。Isaac 7588–7602、モデル枠 7587（RTX 4080）も同設定。別々の非同期周波数ではなく、1 観測 1 応答で再計画する閉ループ比較。
- NaVILA: 7566（RTX 5070 Ti）は非量子化 FP16 をロードしたが、上流の `device_map=auto` による CPU 退避後、RVLN の `.to(cuda)` で `NotImplementedError: Cannot copy out of meta tensor; no data!`。CPU 退避（FP16、GPU 12 GiB 上限）を保持する診断 7606 では生成まで到達したが `ValueError: unrecognized NaVILA action: ''`。有効出力なし、閉ループ未採点。
- 新規モデルのヘルパーは AsyncVLA の inference-only patch、NaVILA の optional FlashAttention patch、および OpenVLA の Transformers fork `bc339d9ad707454c0c115970db43c260067c61ab` を使用。OmniVLA-original と AsyncVLA は決定的ポリシーとして同一初期条件で反復。

## NaVIDA first-action probes

| 保存画像 | 初手が前進 | 試行数 |
| --- | ---: | ---: |
| RaspiCat 実写 | 0 | 10 |
| 高さ 50 cm のスマホ実写 | 10 | 10 |
| Galileo の通路・色補正・clean-view | 0 | 180 |

Galileo の内訳は通路 30 回、色補正 60 回、clean-view 90 回。画像は再利用しており、
180 個の独立した場面ではない。停止・後続動作は別で、初手の採点から高さだけの効果や
閉ループ成功率は推定できない。実機制御は行っていない。

## 再現と成果物

[実測軌跡ビューア（地図なし）](isaac_galileo_viewer.html)。
`bench/scripts/isaac_model_worker.py` をモデル用 Slurm GPU 割当内で起動し、別の GPU 割当内の
隔離 Isaac コンテナで `bench/scripts/run_isaac_closed_loop.py` を実行する。
通信は専用ディレクトリ内の PNG/JSON と CMA 用の深度フレームのみ。
[ISAAC.md](../../bench/ISAAC.md) を参照。実機・共有 ROS グラフには接続していない。

## Attribution

NVIDIA, [PhysicalAI-Robotics-NuRec](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-NuRec),
`nova_carter-galileo`, revision `eadf6816a63fd5b2a66cc1066b5369b6bd44ae06`,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。元データは未変更。重み、元データ、レンダーは Git に含めない。
