# usim Isaac 閉ループ計測 — corridor c01 / Galileo

**seed 0 の一次比較（全モデル比較は未完了）**。ベースは RVLN `c5ab20baa65a51f9390886f5b60cb91ee8e60d8f`、usim `31b09acc00e65ae40d2cee7945d78621eac1593a`。件数 0 は未計測であり、失敗率 100% を意味しない。

## 結果

NaVIDA、CMA、OmniVLA-edge は c01 と Galileo 4 件を各 1 回実行した（15/35 モデル×エピソード組、seed 0）。OmniVLA-edge は Galileo で 2/4 到達し、c01 は全 3 モデルで未到達だった。

| モデル | シーン | n | SR | SPL | 経路 m | 最終距離 m | 衝突/走行 | 生 contact/走行 | 推論 ms | Timeout |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NaVIDA | corridor | 1 | 0.000 | 0.000 | 0.857 | 2.600 | 4.000 | 4.000 | 413.610 | 1 |
| NaVIDA | galileo | 4 | 0.000 | 0.000 | 0.314 | 3.132 | — | 4.500 | 419.149 | 1 |
| CMA_PM_DA_Aug | corridor | 1 | 0.000 | 0.000 | 0.758 | 1.956 | 0.000 | 0.000 | 41.057 | 1 |
| CMA_PM_DA_Aug | galileo | 4 | 0.000 | 0.000 | 0.291 | 3.239 | — | 4.000 | 11.487 | 1 |
| OmniVLA-edge | corridor | 1 | 0.000 | 0.000 | 4.485 | 0.552 | 0.000 | 0.000 | 21.965 | 1 |
| OmniVLA-edge | galileo | 4 | 0.500 | 0.470 | 2.383 | 0.909 | — | 4.000 | 16.935 | 2 |
| OmniVLA-original | corridor | 0 | — | — | — | — | — | — | — | — |
| OmniVLA-original | galileo | 0 | — | — | — | — | — | — | — | — |
| AsyncVLA | corridor | 0 | — | — | — | — | — | — | — | — |
| AsyncVLA | galileo | 0 | — | — | — | — | — | — | — | — |
| NaVILA | corridor | 0 | — | — | — | — | — | — | — | — |
| NaVILA | galileo | 0 | — | — | — | — | — | — | — | — |
| MoVLA Stage A | corridor | 0 | — | — | — | — | — | — | — | — |
| MoVLA Stage A | galileo | 0 | — | — | — | — | — | — | — | — |

モデル別チェックポイント、実行可否、タイムアウト理由、アクション数、各推論のレイテンシーは [summary.json](../../bench/results/isaac_galileo_2026-12-10/summary.json) を参照。MBRA は AsyncVLA/OmniVLA の依存コードであり、このリポジトリには独立した MBRA バックエンドはない。dummy と stub は接続検証用でモデル比較から除外。

## 条件と指標

- c01 は既存の `pilot.json`（ゴール半径 0.3 m、最短距離 2.05 m）。Galileo は [`galileo.json`](../../bench/episodes/galileo.json) の g01–g04（半径 0.5 m）。地図の空き閾値を適用、不明セルを占有扱い、障害物を 0.3 m 膨張し、斜めの角抜けを禁止した 8 近傍 A* でゴール領域までの距離を求めた。各設定が通路の中心付近にあり、記録軌跡との差が最大 0.28 m 未満であることを地図で確認した。g01/g04 は同じ通路の異なる向きで、独立な地形ではない。
- Isaac Sim 6.1.0（pve2ubuntu RTX 5070 Ti）、NaVIDA/CMA の推論は pve4ubuntu RTX 4080（Slurm 7507 とその step）。Docker は `--network none`、Fast DDS は 64 MiB SHM プロファイル、ROS ドメインを分離。Isaac の 640×480 D435 相当カメラ、地上真値 pose、`cmd_vel` を使い、実機・共有 ROS グラフには接続しない。
- NaVIDA は問い合わせごとに予測列の先頭 1 トークンのみを物理実行し、静止後の新しい画像で再推論する。10月の実機用キュー実行器や9月の Gazebo の controller と同一ではない。CMA は同時刻の RGB-D をモデルの入力サイズに変換して使う転移試験で、R2R のカメラ位置・視野・成功半径ではない。
- 最終位置がゴール領域内なら成功。SPL = 成功 × 最短距離 / max(最短距離, 実測経路長)。衝突は usim の障害物接触開始回数。Galileo は床と壁等を単一メッシュで持つため、接触数と障害物衝突数を区別し、後者は未判定とした。位置・コマンドは各試行の `pose.csv` / `cmd.csv` を保存。レイテンシーはモデル内計時の全アクション平均で、起動・伝送・動作時間を含まない。
- 両 OmniVLA と AsyncVLA は言語ゴールを選べるため、今回の言語条件にゴール画像は不要。他モダリティを評価する場合は `run_isaac_closed_loop.py --capture-goal` で同じカメラを使う。ゴール画像データはコミットしない。

## 9月の c01 との比較（参考）

9月の [Gazebo 結果](../../bench/results/live_contacts_spl_2026-09-25.json) では c01 の SPL は AsyncVLA 0.977、OmniVLA-edge 0.971、NaVILA 0.944、OmniVLA-original・MoVLA・NaVIDA は 0。9月の [Isaac OmniVLA-edge](../../bench/results/isaac_omnivla_edge_c01_2026-09-29/slurm-2977.json) は Slurm 2977 でタイムアウト、経路 1.139 m、最終距離 1.312 m、接触 0。エピソードの指示とゴールは同じだが、カメラ・速度制限・制御周期・停止判定は異なり、差をモデル性能の変化とは解釈できない。

## 実測と制約

- シミュレータ: NaVIDA Slurm 7514–7518、CMA 7519–7523、OmniVLA-edge 7524–7528。ローダー: 7507（NaVIDA、CMA step `.0`、OmniVLA-edge step `.1`）、継続枠 7529。スコア表の n と JSON の `valid_run` が実測件数であり、ジョブの投入は実行済みを意味しない。比較は seed 0 のみ。
- 7508 の起動エラーは `TypeError: SimulationConfig.__init__() got an unexpected keyword argument 'contact_out'`。7509 はシミュレータの駆動許可なしで `driven_steps=0`。これらと再投入前の 7510–7513 は集計外。7514 の c01 は同じ NaVIDA ワーカーを再利用したため、7509 の同一指示の履歴が初期条件に残った可能性がある（独立した再現試験ではない）。
- g01 の実測フレームで左の紫コンテナ、右の緑ラベル木製パレット、奥の黒いシャッターを確認。g03 は正面の白い車輪付き機体を確認。Galileo の一部に粒状ノイズ・霞がある。c01 の Isaac 画像では赤マーカーは見えるが、黒い背景で通路の壁の手がかりが弱く、9月の Gazebo 画像と同条件ではない。
- `statx: No such file or directory` だった 9 月の重みのうち NaVILA / AsyncVLA / OmniVLA-original は Hugging Face でダウンロード容量のみ確認（17.0 / 16.6 / 16.0 GB）。実ダウンロード・モデルの初期化・16 GB GPU の OOM 再現は未実施。MoVLA は記録済み Stage A と別の試験重みを混同しない。
- OmniVLA-edge の計測は RVLN の `WaypointPD` にメートル単位の予測列を渡し、速度を 0.2 m/s、角速度を 0.45 rad/s 以下に制限する。0.5 シミュレーション秒の制御区間ごとに再推論する。モデルに停止トークンがないため、ゴール半径到達で評価器が打ち切る。NaVIDA/CMA のモデル停止とは別の停止条件になる。

## 再現と成果物

公開リポジトリまたは権限のあるチェックポイントをステージしてから、`bench/scripts/isaac_model_worker.py` をモデルの Slurm GPU 割当内、`bench/scripts/run_isaac_closed_loop.py` を別の Isaac Slurm GPU 割当内の隔離コンテナで起動する。両者の間は専用ディレクトリの PNG/JSON と CMA の生 depth フレームだけを共有する。Isaac の provider は pin した `usim-isaacsim` をインストールする。準備と URDF は [ISAAC.md](../../bench/ISAAC.md) を参照。

[実測軌跡ビューア（地図画像なし）](isaac_galileo_viewer.html)。地図付き HTML を生成するには:
`bench/scripts/build_isaac_viewer.py --runs RUNS --episodes bench/episodes/pilot.json bench/episodes/galileo.json --map galileo DATA/occupancy_map.yaml --out viewer.html`。生成時に `--map` を省略すると、占有画像を同梱せずに実測姿勢を表示する。ログ・軌跡・代表フレーム・地図付きビューアは作業 sandbox `/workspace/rvln-bench-galileo-20261210/` に保存。データセットおよびレンダーは Git に含めない。

## Attribution

NVIDIA, [PhysicalAI-Robotics-NuRec](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-NuRec), `nova_carter-galileo`, revision `eadf6816a63fd5b2a66cc1066b5369b6bd44ae06`, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。元データは未変更。エピソード・地図上の経路計算・Isaac のレンダーは今回作成した派生物。
