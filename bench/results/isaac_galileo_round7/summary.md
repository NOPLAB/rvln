# Isaac Galileo Round 7

投入 72/72、採点有効 55/72（旧閉ループ結果を含めません）。

`c01` は採点条件の対照。今回の 72 走行には含めません。

SR・SPL・距離・生接触は採点有効走行の平均。推論 p50 は全応答の中央値。
生接触は床・車輪を含む接触イベントで、障害物衝突数ではありません。
Timeout は有効走行の予算超過のみ。Slurm・Isaac・ハーネス異常は除外します。

| モデル | 有効/予定 | SR | SPL | 平均経路 m | 平均最終距離 m | 生接触/走行 | 推論 p50 ms | Timeout |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NaVIDA | 8/12 | 0.000 | 0.000 | 0.372 | 2.980 | 3.000 | 419.589 | 0 |
| CMA_PM_DA_Aug | 9/12 | 0.000 | 0.000 | 0.280 | 3.276 | 3.000 | 9.052 | 0 |
| OmniVLA-edge | 11/12 | 0.182 | 0.179 | 1.803 | 1.448 | 3.000 | 19.647 | 0 |
| OmniVLA-original | 11/12 | 0.182 | 0.167 | 1.776 | 1.409 | 3.818 | 126.910 | 0 |
| AsyncVLA | 11/12 | 0.182 | 0.176 | 1.777 | 1.498 | 4.091 | 143.978 | 0 |
| NaVILA | 5/12 | 0.000 | 0.000 | 1.553 | 2.125 | 4.000 | 3805.582 | 0 |

## 終了理由

| モデル | 有効な走行の終了理由 | 無効・実行中・未投入 |
|---|---|---|
| NaVIDA | `action_limit` 8 | `harness_error` 4 |
| CMA_PM_DA_Aug | `action_limit` 9 | `harness_error` 3 |
| OmniVLA-edge | `action_limit` 9、`goal_radius` 2 | `harness_error` 1 |
| OmniVLA-original | `action_limit` 9、`goal_radius` 2 | `harness_error` 1 |
| AsyncVLA | `action_limit` 9、`goal_radius` 2 | `harness_error` 1 |
| NaVILA | `action_limit` 5 | `harness_error` 7 |
