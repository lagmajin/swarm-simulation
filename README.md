# swarm-simulation

[![CI](https://github.com/lagmajin/swarm-simulation/actions/workflows/ci.yml/badge.svg)](https://github.com/lagmajin/swarm-simulation/actions/workflows/ci.yml)

Boids モデルによる群れ(フロッキング)シミュレーションの研究用リポジトリです。
Reynolds の3つの操舵規則(分離・整列・結合)を 2 次元トーラス(周期境界)上で実装し、
秩序パラメータなどのメトリクスを記録できます。

![flocking demo](docs/flock.gif)

## 特徴

- NumPy でベクトル化した O(N²) 近傍探索
- 周期境界(トーラス)上の最短距離で近傍を計算
- 乱数シード固定で再現可能な実験
- メトリクスを CSV / グラフ / GIF アニメーションとして保存

## クイックスタート

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# 実験を実行(結果は results/seed0/ に保存)
python scripts/run_experiment.py --steps 500 --seed 0

# テスト
pytest
```

## モデル

各エージェント i は位置 r_i と速度 v_i を持ち、知覚半径 R 内のエージェントを近傍 N(i)
とする。毎ステップ、次の加速度で速度を更新する:

```
v̇_i = w_s · s_i + w_a · a_i + w_c · c_i + η · ξ_i
```

- 分離 `s_i = -Σ_{j∈S(i)} (r_j - r_i) / |r_j - r_i|²` (S(i) は分離半径内の近傍)
- 整列 `a_i = ⟨v_j⟩_{j∈N(i)} - v_i`
- 結合 `c_i = ⟨r_j - r_i⟩_{j∈N(i)}`(局所重心への操舵)
- `ξ_i` はガウスノイズ、`η` はその強度

操舵項は Reynolds の最大操舵力 `F_max` でクリップされる
(`|w_s·s_i + w_a·a_i + w_c·c_i| <= F_max`)。これがないと密集時に分離項が
支配して整列が壊れるため、`max_force` は秩序形成に重要なパラメータである。

速度は `[v_min, v_max]` にクリップされ、位置はトーラス上でラップされる。

## メトリクス

| 指標 | 定義 | 意味 |
| --- | --- | --- |
| 偏極度 Φ | `|Σ v̂_i| / N` | 0 は無秩序、1 は完全整列 |
| 平均最近傍距離 | 各エージェントから最寄り個体までの平均距離 | 群れの密度 |
| 平均近傍数 | 知覚半径内の平均個体数 | 局所的結合度 |

各ステップの値は `metrics.csv` に、時系列は `metrics.png` に保存される。

## 実験

パラメータは `experiments/default.json` で管理する。CLI から上書きもできる:

```powershell
python scripts/run_experiment.py --config experiments/default.json --n 1000 --steps 1000 --seed 1
```

出力(`results/seed<SEED>/`):

- `metrics.csv` -- 各ステップの指標
- `metadata.json` -- 実効パラメータ、seed、実行step数、snapshot間隔、animation設定
- `metrics.png` -- 指標の時系列
- `final_state.png` -- 最終状態のスナップショット
- `flock.gif` -- 群れのアニメーション

`--snapshot-every K`を指定するとGIFの中間フレームを間引きますが、実験の最終stepは常に含めます。`--no-animation`を指定した場合はGIFを作りません。

Boids出力の生成途中でエラーが起きると、run directoryに`.boids-output-incomplete`が残り、次回の同じseedへの実行を拒否します。成果物一式を完全なバックアップから戻すか、内容を確認・退避してからマーカーを手動で削除してください。このマーカーは複数ファイルを自動復元するものではありません。

## プロジェクト構成

```
src/swarm_sim/
  boids.py     # シミュレーション本体(近傍探索・操舵規則)
  flight.py    # 2D/3D 飛翔昆虫向け点群キネマティクス
  metrics.py   # 秩序パラメータ・診断指標
  viz.py       # スナップショット・アニメーション・グラフ
  species.py   # ハエ/蚊の仮説種別プロファイル
  calibration.py # 実測軌跡からの種別統計推定
  cg_animation.py # 外部CG用の視覚演出(翅・大きさ)
  cg_export.py # 3D軌跡を低ポリゴンOBJプロキシへ変換
scripts/run_experiment.py   # 実験ランナー
scripts/run_flight_experiment.py # 2D/3D点群軌跡・指標エクスポート
scripts/export_cg_points.py     # 3D軌跡をステップ別OBJプロキシへ変換
scripts/render_flight_preview.py # Blender不要の2D/3D PNGプレビュー
scripts/blender_render_flight.py # Blenderで昆虫群集をレンダリング(静止画/MP4)
scripts/run_species_ablation.py # ハエのみ/蚊のみ/混合の種別アブレーション
scripts/calibrate_species.py    # 実測形式CSVから種別統計を推定しプロファイルと比較
scripts/convert_vanbreugel_trajectories.py # Van Breugelハエ実測軌跡を本スキーマへ変換
scripts/convert_mosquito_trajectories.py # Photonic Fence蚊実測軌跡を本スキーマへ変換
scripts/run_downsample_check.py # 実測軌跡の間引き検証（speed/turn）
scripts/run_predator_ablation.py # 捕食者あり/なしのアブレーション
scripts/run_leader_ablation.py   # リーダーあり/なしのアブレーション
scripts/run_parameter_sweeps.py  # リーダー割合/知覚・捕食者回避の掃引
scripts/run_leader_velocity_ablation.py # リーダー速度整列項の有無比較
scripts/run_leader_removal_recovery.py # リーダー除去後の回復実験
scripts/run_waypoint_speed_sweep.py     # ウェイポイント角速度の掃引
scripts/run_rebound_ablation.py         # 除去後リバウンドの機構分解
scripts/run_rebound_mechanism.py        # 壁衝突率・持続性つき機構分解(ノイズ/旋回)
experiments/default.json    # 実験パラメータ
experiments/flying_*.json   # 2D/3D点群の初期設定
tests/                      # pytest
research/                   # テーマ別研究メモ(boids/vicsek/捕食者/リーダー追従)
```

Van Breugel converterは変換CSVとprovenance metadataをステージングしてから公開します。
公開途中の失敗で`.converted.csv.conversion-incomplete`が残った場合は、両ファイルを
調査・復旧してからmarkerを手動削除してください。markerがある間は再変換を拒否します。

### 飛翔点群の実験と結果スキーマ

2D/3Dの点群モデルは既存Boidsと分離してあります。規則は仮説として個別に設定し、初期設定では整列・凝集を無効にしています。

```powershell
python scripts/run_flight_experiment.py --config experiments/flying_2d.json --steps 300 --seed 0
python scripts/run_flight_experiment.py --config experiments/flying_3d.json --steps 300 --seed 0
```

出力は `results/flight/<config>/seed<SEED>/` 以下です。`<config>`は設定ファイル名から
`.json`を除いた値です。predator有効時は`predator.csv`も出力します。

| ファイル | 1行の単位・列 | 欠損値 |
| --- | --- | --- |
| `trajectory.csv` | 記録stepごと・agentごと。`run_id,step,time,agent_id,species,role`、位置`x,y[,z]`、速度`v_x,v_y[,v_z]` | このCSVでは列自体を省略しない |
| `metrics.csv` | 全step（step 0と最終stepを含む）ごと。`step,wall_collision_rate,velocity_persistence,predator_distance_mean,predator_distance_min,within_avoidance_fraction,leader_count,leader_distance_mean,leader_reach_fraction,follower_leader_velocity_alignment,follower_waypoint_velocity_alignment,polarization,mean_speed,mean_nearest_distance,mean_neighbors,inside_fraction` | 該当機能が無効／未定義なら`NaN`。例: predator無効時のpredator指標、leader不在時のleader指標 |
| `predator.csv` | predator有効時のみ、全stepごと。`step,time,x,y[,z],v_x,v_y[,v_z]` | predator無効時はファイルを出力しない |
| `metadata.json` | seed、step数、記録間隔、単位・座標系、実効パラメータ | 該当なし |

`--snapshot-every K`はtrajectoryだけを間引きます。metricsとpredatorは毎stepです。
ablation／sweepのtail集計はstep 0を含むhistoryの後半を使います。CSVの
`*_tail_valid_samples`列は平均に使えた有限値の数で、平均のNaN除外ポリシー自体は
変更しません。0件なら平均値はNaNです。イベント回復実験のwindowは別定義で、
`[start, end)`の半開区間です。

小規模な3D実験から簡易PNGまで（Blender不要）:

```powershell
python scripts/run_flight_experiment.py `
  --config experiments/flying_3d_mixed.json --steps 3 --seed 4 --n 4 `
  --snapshot-every 1 --output results/smoke-flight
python scripts/run_flight_experiment.py `
  --config experiments/flying_3d_predator.json --steps 3 --seed 4 --n 4 `
  --snapshot-every 1 --output results/smoke-flight
python scripts/render_flight_preview.py `
  --trajectory results/smoke-flight/flying_3d_mixed/seed4/trajectory.csv `
  --step 3 --output results/smoke-preview/mixed.png --width 320 --height 200
python scripts/render_flight_preview.py `
  --trajectory results/smoke-flight/flying_3d_predator/seed4/trajectory.csv `
  --predator-trajectory results/smoke-flight/flying_3d_predator/seed4/predator.csv `
  --step 3 --output results/smoke-preview/predator.png --width 320 --height 200
```

出力列・行数・PNGシグネチャと寸法は自動検査できます。目視確認は不要ですが、
ソフトプレビューは形式・寸法のみを保証し、見た目や画質は評価しません。
Blenderの高度なscene／動画レンダーは任意です。

3D軌跡はBlenderで昆虫群集として描画できます（手続き生成の低ポリゴン昆虫に脚・触角・翅脈を含み、速度由来の姿勢と決定的な翅ばたきを付与。ハエ型・蚊型の種別プロファイル `src/swarm_sim/species.py` で体格・翅・脚・羽ばたきを描き分け、既定で混合表示する。質感はプロシージャルノードによる腹部の帯模様・胸部の縦縞で表現する。実測ベースの種モデルはまだありません（2026-12-27 にVan Breugelハエ実測軌跡による較正は実施済み: `research/species-calibration/`）。種別プロファイルの飛行パラメータ（速度・旋回・知覚）は点群シミュレーションにも適用され、軌跡CSVの `species` 列を通じてレンダー側へ引き継がれます。

Blenderを使わず簡易PNGプレビューを作る場合:

```powershell
python scripts/render_flight_preview.py `
  --trajectory results/flight/flying_3d/seed0/trajectory.csv `
  --step 300 --output results/flight-preview.png

# predator.csvを同じstepに重ねる場合
python scripts/render_flight_preview.py `
  --trajectory results/flight/flying_3d_predator/seed0/trajectory.csv `
  --predator-trajectory results/flight/flying_3d_predator/seed0/predator.csv `
  --step 300 --output results/flight-preview-predator.png
```

このソフトプレビューはMatplotlibの2D/3D scatter表示です。出力ファイルの形式・寸法は自動検査できますが、目視品質やBlenderの見た目との一致は保証しません。`--output`はtrajectory／predator入力と別のパスにしてください（入力CSVへの上書きは拒否）。寸法は正の整数です。PNG書き込みに失敗した場合、既存のプレビューは保持されます。

```powershell
blender --background --python scripts/blender_render_flight.py -- `
  --trajectory results/flight/flying_3d/seed0/trajectory.csv `
  --output-dir results/cg-video --agents 60 --start-step 0 --end-step 47 `
  --width 640 --height 360 --format mp4
```

![3DCG昆虫群集](docs/flying_cg.jpg)

### 種別較正レポート

`scripts/calibrate_species.py`は`calibration.json`、`species_stats.csv`、
`profile_comparison.csv`を同じ出力先へ保存します。JSONには入力trajectoryのSHA-256と、
`analysis`欄にframe／agent subsampling、wrap設定、world sizeを記録します。
3ファイル公開途中に
失敗した場合は`.calibration-output-incomplete`が残り、同じ出力先への再実行を拒否
します。完全なバックアップから一式を復元するか、出力を調査・退避してからmarkerを
手動削除してください。自動復旧は行いません。

`run_waypoint_speed_sweep.py`のmetadata／summary公開にも同じ検出方式を使います。
失敗時は出力先の`.waypoint-speed-output-incomplete`を確認・復旧するまで再実行を拒否
します。
`run_leader_velocity_ablation.py`もmetadata／summaryの公開を保護し、
`.leader-velocity-output-incomplete`が残る場合は同様に復旧後の再実行が必要です。
`run_species_ablation.py`も同様に`.species-ablation-output-incomplete`で公開途中の
失敗を検出し、出力確認・復旧まで同じディレクトリへの再実行を拒否します。

## ライセンス

MIT
