> **再評価対象（採点外）:** この資料は Isaac の物理時刻修正前の測定です。SR・SPL 等をモデル比較に使わないでください。[Round 5 検証状況](../isaac_galileo_round5/REPORT.md) を参照。

# 検証済み実測と進捗（暫定）

| モデル | シーン | 条件 | 有効/件数 | SR | SPL | 経路 m | 最終距離 m | 衝突/走行 | 生 contact/走行 | 推論 ms | Timeout | 終了理由・状態 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NaVIDA | c01 | active-drive-c01 | 2/3 | 0.000 | 0.000 | 1.000 | 2.765 | 0.000 | 0.000 | 475.709 | 0 | action_limit=2, running=1 |
| NaVIDA | g01 | legacy-galileo | 3/3 | 0.000 | 0.000 | 1.383 | 1.231 | — | 4.000 | 423.821 | 1 | action_limit=2, legacy_time_limit=1 |
| NaVIDA | g02 | legacy-galileo | 3/3 | 0.000 | 0.000 | 0.301 | 3.123 | — | 4.667 | 422.090 | 1 | action_limit=2, legacy_time_limit=1 |
| NaVIDA | g03 | legacy-galileo | 3/3 | 0.000 | 0.000 | 0.236 | 3.231 | — | 4.000 | 416.416 | 2 | action_limit=1, legacy_time_limit=2 |
| NaVIDA | g04 | legacy-galileo | 3/3 | 0.000 | 0.000 | 0.229 | 4.073 | — | 4.000 | 416.286 | 2 | action_limit=1, legacy_time_limit=2 |
| CMA_PM_DA_Aug | c01 | active-drive-c01 | 0/3 | — | — | — | — | — | — | — | — | pending=3 |
| CMA_PM_DA_Aug | g01 | legacy-galileo | 3/3 | 0.000 | 0.000 | 0.442 | 2.322 | — | 4.000 | 20.694 | 0 | action_limit=3 |
| CMA_PM_DA_Aug | g02 | legacy-galileo | 1/3 | 0.000 | 0.000 | 0.182 | 3.187 | — | 4.000 | 8.139 | 0 | action_limit=1, harness_error=2 |
| CMA_PM_DA_Aug | g02 | episode-time-galileo-fixed | 0/2 | — | — | — | — | — | — | — | — | pending=2 |
| CMA_PM_DA_Aug | g03 | legacy-galileo | 3/3 | 0.000 | 0.000 | 0.179 | 3.262 | — | 4.000 | 7.851 | 0 | action_limit=3 |
| CMA_PM_DA_Aug | g04 | legacy-galileo | 3/3 | 0.000 | 0.000 | 0.094 | 4.024 | — | 4.000 | 8.233 | 0 | action_limit=3 |
| OmniVLA-edge | c01 | active-drive-c01 | 0/3 | — | — | — | — | — | — | — | — | pending=3 |
| OmniVLA-edge | g01 | legacy-galileo | 3/3 | 1.000 | 0.954 | 1.675 | 0.428 | — | 4.000 | 25.349 | 0 | goal_reached=3 |
| OmniVLA-edge | g02 | legacy-galileo | 3/3 | 0.667 | 0.607 | 2.768 | 0.613 | — | 4.000 | 16.864 | 1 | goal_reached=2, legacy_time_limit=1 |
| OmniVLA-edge | g03 | legacy-galileo | 3/3 | 0.000 | 0.000 | 2.722 | 0.800 | — | 4.000 | 16.738 | 3 | legacy_time_limit=3 |
| OmniVLA-edge | g04 | legacy-galileo | 3/3 | 0.000 | 0.000 | 2.797 | 1.521 | — | 4.000 | 16.492 | 3 | legacy_time_limit=3 |
| OmniVLA-original | c01 | active-drive-c01 | 0/3 | — | — | — | — | — | — | — | — | pending=3 |
| OmniVLA-original | g01 | legacy-galileo | 3/3 | 1.000 | 0.866 | 1.844 | 0.453 | — | 3.667 | 131.370 | 0 | goal_reached=3 |
| OmniVLA-original | g02 | legacy-galileo | 3/3 | 0.000 | 0.000 | 1.622 | 1.754 | — | 4.000 | 130.693 | 3 | legacy_time_limit=3 |
| OmniVLA-original | g03 | legacy-galileo | 3/3 | 0.000 | 0.000 | 2.832 | 0.794 | — | 4.000 | 131.514 | 3 | legacy_time_limit=3 |
| OmniVLA-original | g04 | legacy-galileo | 3/3 | 0.333 | 0.314 | 2.875 | 1.339 | — | 4.000 | 132.338 | 2 | goal_reached=1, legacy_time_limit=2 |
| AsyncVLA | c01 | active-drive-c01 | 0/3 | — | — | — | — | — | — | — | — | pending=3 |
| AsyncVLA | g01 | legacy-galileo | 3/3 | 1.000 | 0.935 | 1.708 | 0.451 | — | 4.000 | 147.819 | 0 | goal_reached=3 |
| AsyncVLA | g02 | legacy-galileo | 3/3 | 0.000 | 0.000 | 1.848 | 1.526 | — | 4.000 | 145.923 | 3 | legacy_time_limit=3 |
| AsyncVLA | g03 | legacy-galileo | 3/3 | 0.000 | 0.000 | 2.349 | 1.223 | — | 4.333 | 149.421 | 3 | legacy_time_limit=3 |
| AsyncVLA | g04 | legacy-galileo | 3/3 | 0.333 | 0.317 | 3.183 | 0.996 | — | 4.000 | 149.300 | 2 | goal_reached=1, legacy_time_limit=2 |
| NaVILA | c01 | 未計測 | 0/0 | — | — | — | — | — | — | — | — | 未投入 |
| NaVILA | g01 | 未計測 | 0/0 | — | — | — | — | — | — | — | — | 未投入 |
| NaVILA | g02 | 未計測 | 0/0 | — | — | — | — | — | — | — | — | 未投入 |
| NaVILA | g03 | 未計測 | 0/0 | — | — | — | — | — | — | — | — | 未投入 |
| NaVILA | g04 | 未計測 | 0/0 | — | — | — | — | — | — | — | — | 未投入 |
| MoVLA Stage A | c01 | 未計測 | 0/0 | — | — | — | — | — | — | — | — | 未投入 |
| MoVLA Stage A | g01 | 未計測 | 0/0 | — | — | — | — | — | — | — | — | 未投入 |
| MoVLA Stage A | g02 | 未計測 | 0/0 | — | — | — | — | — | — | — | — | 未投入 |
| MoVLA Stage A | g03 | 未計測 | 0/0 | — | — | — | — | — | — | — | — | 未投入 |
| MoVLA Stage A | g04 | 未計測 | 0/0 | — | — | — | — | — | — | — | — | 未投入 |
