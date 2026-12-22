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
- `metrics.png` -- 指標の時系列
- `final_state.png` -- 最終状態のスナップショット
- `flock.gif` -- 群れのアニメーション

## プロジェクト構成

```
src/swarm_sim/
  boids.py     # シミュレーション本体(近傍探索・操舵規則)
  metrics.py   # 秩序パラメータ・診断指標
  viz.py       # スナップショット・アニメーション・グラフ
scripts/run_experiment.py   # 実験ランナー
experiments/default.json    # 実験パラメータ
tests/                      # pytest
```

## ライセンス

MIT
