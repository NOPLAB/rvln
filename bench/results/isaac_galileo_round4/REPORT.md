> **再評価対象（採点外）:** この資料は Isaac の物理時刻修正前の測定です。SR・SPL 等をモデル比較に使わないでください。[Round 5 検証状況](../isaac_galileo_round5/REPORT.md) を参照。

# Isaac Galileo ベンチマーク — round 4 暫定報告

**集計は暫定。未完了・無効のジョブは SR/SPL 等に含めない。**
[実測集計](summary.md)・[JSON](summary.json)・[終了理由・Slurm 台帳](end-reason.tsv)・[軌跡ビューア](viewer.html)・[c01 図](c01.svg)。

## 廊下の無モデル試験

Slurm **7612**、pve2ubuntu / RTX 5070 Ti、`COMPLETED 0:0`、コンテナ exit 0。`DRIVE_SMOKE_OK forward=0.525 m path=0.550 m`。指令は +0.20 m/s を 5.000 sim 秒（+1.000 m）、ヨー指令 0°。開始座標系の実測は前進 **+0.525 m**、横変位 −0.002 m、相対ヨー **+0.205°**、経路 0.550 m、衝突 0。前進量 0.50 m 以上という既定ゲートには合格し、この試行で逆走はない。距離は指令積分の 52.5% で、速度の量的追従は未確認。指令ログは publish 側、Isaac は 135 ステップで非ゼロ指令を適用したが、個別受信と車輪速度の時系列はなく、この差の原因は特定していない。

## 走行ごとの条件

- **`active-drive-c01`**: 全方策でゴール領域の自動停止（ゴール 2.35 m、半径 0.30 m は変更なし）、駆動中の sim 120 秒、壁時計監視 660 秒（異常扱い）。
- **`legacy-galileo`**: 旧 `galileo` の 60 走行（58 有効、CMA g02 seed 0/1 無効）。全エピソードの sim 120 秒と壁時計 330 秒で、推論待ちも時間に入る。
- **`episode-time-galileo-fixed`**: Galileo の再走行では時間軸と停止条件は旧と同じだが、推論直後・プリミティブ途中にも予算を確認する。旧 #7538 のように 120 sim 秒を超過した走行は終了理由が変わり得るため、旧条件と混ぜない。全 60 件の同一条件再走行は未完了。Galileo の接触には床が含まれ得るので障害物衝突は計上せず、生 contact のみを示す。
- MoVLA Stage A: **weights absent**。MBRA: 独立した方策としては対象外（AsyncVLA のヘッド資材としての依存とは別）。

## Slurm と再現性

- 再投入台帳は #7643–7653（pve4ubuntu / RTX 4080 の worker #7642）と #7659–7661、#7664–7666（同ノードの worker #7658/#7663）。初回の語彙・mailbox 親ディレクトリ不備を直し、実験フォルダー以外は変更していない。
- NaVILA 固定入力検証は #7657。pve1ubuntu で待機した #7614 を置き換え、pve4ubuntu の RTX 4080 で PR #44 HEAD `785433a6fb74aa4afb8542c7083408fd988523e6` の CPU offload 対応を使用する。GPU 出力なしに ready 化・閉ループ走行は行わない。
- Isaac の追加適格性試験は pve1ubuntu #7669/#7671（CPU 資源待ち）、pve4ubuntu #7670（モデル作業の終了待ち）。本番の割り当て前に同じ隔離構成で試す。新規ジョブは `mechanigaharakizashi` を除外し、実測 GPU は各ログから取得する。
- PR #43 ハーネス修正は `0650aa59004465aa8c77a4e74a8e7b9d38d67fd1`。Isaac は `--network none` の usim sim に限定し、実機・共有 ROS グラフなし。
