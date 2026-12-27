# 種別プロファイルの実測較正（2026-12-27）

種別プロファイル（速度・旋回・加速度の上限）を実測軌跡データで推定し、現在の仮説と比較した記録。

## データ（外部）

Van Breugel lab `drosophila_body_orientation_predictor` の example trajectories を使用した。
元データは SplitFlowOptoTracking の free-flight *Drosophila melanogaster* 軌跡（laminar / varwind 条件）であり、列は `x,y,z`（メートル）、`xvel,yvel,zvel`（m/s）、`time`（秒）、`frame`（100 Hz）。

- 取得元: <https://github.com/vanbreugel-lab/drosophila_body_orientation_predictor>
- ファイル: 18個（1ファイル = 1個の単独飛行スニペット、`experiments.csv` / `README.txt` は Zenodo 由来のメタデータ）

## 変換

`scripts/convert_vanbreugel_trajectories.py` で、各ファイルを本リポジトリの軌跡CSVスキーマ
（`step,time,agent_id,species,x,y,z,v_x,v_y,v_z`）へ変換した。

- 出力: `results/external-vanbreugel/converted_fly.csv`（8131行、18エージェント）
- provenance: `results/external-vanbreugel/converted_fly.metadata.json`

変換の注意: 各ファイルは単独飛行スニペットのため、エージェント間で同時刻のフレームが存在せず、
最近傍距離（nearest-neighbor）統計は推定できない（`nan`）。

## 較正

`scripts/calibrate_species.py` で推定:

```powershell
python scripts/calibrate_species.py --trajectory results/external-vanbreugel/converted_fly.csv
```

- 出力: `results/calibration/converted_fly/{species_stats.csv, profile_comparison.csv, calibration.json}`

## 結果（fly のみ）

`profile_comparison.csv` の比率（estimate / profile）:

| metric | profile | estimate | ratio |
| --- | --- | --- | --- |
| speed_median | min_speed 0.5 | 0.2569 | 0.51 |
| speed_p95 | max_speed 2.4 | 0.4681 | 0.20 |
| turn_rate_p95 | max_turn_rate 1.6 | 18.11 | 11.3 |
| acceleration_p95 | max_acceleration 0.5 | 4.67 | 9.3 |

- speed の推定（中央 0.257 m/s）は現在の profile の下限 0.5 の約半分。
- turn_rate_p95（18.1）と acceleration_p95（4.67）は現在の上限（1.6 / 0.5）を大きく超える。
- nearest_neighbor はこのデータでは `nan`（同時刻フレームなし）。

`scripts/run_downsample_check.py` による間引き検証（1/5/10/20）:

```powershell
python scripts/run_downsample_check.py --trajectory results/external-vanbreugel/converted_fly.csv
```

```powershell
python scripts/run_downsample_check.py --trajectory results/external-mosquito/converted_mosquito.csv
```

```powershell
python scripts/run_downsample_check.py --trajectory results/external-mosquito/converted_mosquito_regular.csv
```

fly（stride 1/5/10/20）:

- stride=1 (100 Hz): speed_median=0.257, turn_median=3.66, turn_p95=18.11
- stride=5 (20 Hz): speed_median=0.257, turn_median=3.29, turn_p95=18.03
- stride=10 (10 Hz): speed_median=0.256, turn_median=3.12, turn_p95=16.94
- stride=20 (5 Hz): speed_median=0.256, turn_median=2.81, turn_p95=11.26

mosquito（同 stride）:

- stride=1 (nominal 100 Hz): speed_median=0.537, turn_median=11.68, turn_p95=89.50
- stride=5 (nominal 20 Hz): speed_median=0.534, turn_median=5.61, turn_p95=34.10
- stride=10 (nominal 10 Hz): speed_median=0.532, turn_median=4.63, turn_p95=21.25
- stride=20 (nominal 5 Hz): speed_median=0.531, turn_median=2.93, turn_p95=10.18

速度中央値は両データでほぼ不変、turn_p95 は間引きで減少（旋回率は間引きで過小評価される）。

したがって、実測データは現在の種別プロファイルの上限を支持しない。
プロファイルは仮説のままで、較正は未反映（プロファイル更新は今後の課題）。

## レンダリング

変換済み軌跡を Blender で描画した静止画:

```powershell
blender --background --python scripts/blender_render_flight.py -- `
  --trajectory results/external-vanbreugel/converted_fly.csv `
  --output-dir results/cg-external-fly --agents 18 `
  --start-step 0 --end-step 25113 --stills 0,1256,25113 --width 960 --height 540
```

出力: `results/cg-external-fly/still_000000.png`、`still_001256.png`、`still_025113.png`。
実測ヒューズの位置・速度はシミュレータの昆虫プロファイルとは異なるため、
見た目は「実測軌跡を点群として描画」したものであり、種モデルとの対応は未検証。

## 蚊実測（2026-12-27 追加）

もう1つの外部データとして、Zenodo record 15277051（"Original Data of Predicting Mosquito Flight Behavior Using Bayesian Dynamical Systems Learning"）の `1-31-25-Anopheles.csv` を使用した。これは Photonic Fence による Aedes aegypti の3D追跡（3561個の個体、182615行）で、列は `id, datetime, x_cm, y_cm, z_cm, speed_mps, acceleration_mps2, distance_cm`（位置はセンチメートル）。

### 変換

`scripts/convert_mosquito_trajectories.py` で、各個体を `agent_id` に振り分け、座標をメートルへ変換した。速度は同個体の連続サンプル間の位置差分から導出した（ソースはサンプルごとの速さは提供するが個軸速度は提供しない）。時刻はユニークな datetime から step を割り当て、異なる個体が同時刻に記録される（nearest_neighbor は推定可能）。

- 出力: `results/external-mosquito/converted_mosquito.csv`（182615行、53948 step、3561エージェント）
- provenance: `results/external-mosquito/converted_mosquito.metadata.json`。source filenameとSHA-256を含み、同名入力の差し替えも識別できる。

### 較正

```powershell
python scripts/calibrate_species.py --trajectory results/external-mosquito/converted_mosquito.csv
```

- 出力: `results/calibration/converted_mosquito/{species_stats.csv, profile_comparison.csv, calibration.json}`

### 結果（mosquito）

`profile_comparison.csv` の比率（estimate / profile）:

| metric | profile | estimate | ratio |
| --- | --- | --- | --- |
| speed_median | min_speed 0.25 | 0.5366 | 2.15 |
| speed_p95 | max_speed 1.1 | 1.2301 | 1.12 |
| turn_rate_p95 | max_turn_rate 0.9 | 89.50 | 99.4 |
| acceleration_p95 | max_acceleration 0.25 | 55.42 | 221.7 |

- speed の推定（中央 0.537 m/s）はソースの `speed_mps` 中央値（0.545）と一致しており、速度は位置差分で妥当に再現できた。
- turn_rate_p95（89.5）と acceleration_p95（55.4）は現在の上限（0.9 / 0.25）を大きく超える。データは時刻間隔が不規則（0.01〜0.1 s）で、位置ノイズが大きいため、これらの推定は過大評価の可能性が高い。推定器は各個体の実際の時刻差で正規化する。
- nearest_neighbor はこのデータでは推定可能（mean 約1.45）。

### 間隔正規化サブセット（10ms連続の個体のみ）

`scripts/convert_mosquito_trajectories.py` に `--regular-dt 0.01` を渡すと、連続間隔がすべて0.01 s（10ms）の個別だけを残した変換ができる:

```powershell
python scripts/convert_mosquito_trajectories.py --input results/external-mosquito/1-31-25-Anopheles.csv --output results/external-mosquito/converted_mosquito_regular.csv --regular-dt 0.01
```

- 出力: `results/external-mosquito/converted_mosquito_regular.csv`（5058行、549エージェント）
- 較正: `python scripts/calibrate_species.py --trajectory results/external-mosquito/converted_mosquito_regular.csv`
- 出力: `results/calibration/converted_mosquito_regular/`

結果（比率）:

| metric | profile | estimate | ratio |
| --- | --- | --- | --- |
| speed_median | min_speed 0.25 | 0.3646 | 1.46 |
| speed_p95 | max_speed 1.1 | 1.1801 | 1.07 |
| turn_rate_p95 | max_turn_rate 0.9 | 214.98 | 238.9 |
| acceleration_p95 | max_acceleration 0.25 | 66.26 | 265.1 |

速度・旋回・加速度とも全データと同方向の偏り（速度中央値が0.537→0.365と減少）で、実測が現在のプロファイル上限を支持しないという結論は変わらない。

`scripts/run_downsample_check.py` によるこのサブセットの間引き検証:

- stride=1 (100 Hz): speed_median=0.365, turn_p95=214.98
- stride=5 (20 Hz): speed_median=0.358, turn_p95=59.03
- stride=10 (10 Hz): speed_median=0.398, turn_p95=30.01
- stride=20 (5 Hz): speed_median=0.424, turn_p95=11.67

turn_p95 は間引きで減少（過小評価）するが、速度中央値は一定から大きく外れる。

### レンダリング

変換済み軌跡を Blender で描画した静止画（`--agents 40` で先頭40個体）:

```powershell
blender --background --python scripts/blender_render_flight.py -- `
  --trajectory results/external-mosquito/converted_mosquito.csv `
  --output-dir results/cg-external-mosquito --agents 40 `
  --start-step 0 --end-step 53947 --stills 0,1000,53947 --width 960 --height 540
```

出力: `results/cg-external-mosquito/still_000000.png`、`still_001000.png`、`still_053947.png`。
実測軌跡はシミュレータの昆虫プロファイルとは異なるため、見た目は「実測軌跡を点群として描画」したものであり、種モデルとの対応は未検証。
