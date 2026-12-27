# 飛翔昆虫群集 3DCG

## 目的と原則

点群シミュレーションの結果を、研究の読解性を損なわずに3DCGで可視化・映像化する。Blender、Unity、Unreal、Three.js等の基盤は未決定。科学的な状態データと映像上の演出を分離し、CG側から実験結果を上書きしない。

## データ受け渡し

必須項目は `run_id`、`step`、`time`、`agent_id`、位置、速度。任意項目は加速度、個体属性、群れ・役割ラベル、境界イベント。単位、座標系、記録間隔、全パラメータ、seed、スキーマ版も付ける。

軌跡データを正とし、補間フレームは派生物として区別する。交換形式は実装基盤選定後に決める。現行2Dモデルの奥行き付けは、3D物理シミュレーションと混同しない。

## 表現仕様

- 遠景・大量個体は簡略形状、中景は分離した体節・翅、注目個体のみ高精細とするLOD構成。
- 進行方向は速度から導出し、低速時の向きの揺れや急な反転を抑える。演出用ロール・ピッチは観測値と分けて記録。
- 羽ばたき位相は個体IDとseedから決定的に求め、再生順で変化しないようにする。周波数・振幅は初期段階では視覚パラメータとして独立管理。
- 検証用プレビュー、研究発表用、最終品質レンダーを分ける。カメラ、照明、色、解像度、fps、補間、レンダラー設定を保存する。
- 軌跡や密度を読み取る標準表示では、過度なモーションブラーや被写界深度を避ける。

## 実験と検証

1. 小規模データで座標・時刻・向きの取り込みを照合。
2. 少数個体でモデル、羽ばたき、カメラを確認。
3. 個体数を段階的に増やし、シミュレーション時間と描画時間、メモリ、出力容量を別々に測定。
4. 同一入力・設定で再レンダーし、決定性を確認。
5. 位置再構成誤差、代表静止画、LOD遷移、色・カメラによる誤読を検証。

入力データのハッシュ、アセット版、可視化設定、ソフトウェア版を出力に添付する。高品質映像はシミュレーション結果確定後に生成する。

## 現在利用できる入力

点群ランナー `scripts/run_flight_experiment.py` が `trajectory.csv` と `metadata.json` を出力する。CSVにはrun、step、time、agent ID、位置、速度が含まれ、2D/3Dのどちらも同じ列規約を使う（座標列数は次元に応じる）。

3D軌跡については `scripts/export_cg_points.py` がステップごとのOBJを出力できる（各個体は速度方向に伸びた低ポリゴン八面体プロキシ）。これは外部CGツールで座標・時刻・向きを確認するための受け渡し。

```powershell
python scripts/export_cg_points.py --trajectory results/flight/flying_3d/seed0/trajectory.csv --output results/cg-points/seed0
```

## Blenderによる昆虫群集レンダー（実装済み）

`scripts/blender_render_flight.py` は3D軌跡から、手続き生成の低ポリゴン昆虫（頭・胸・腹・目・左右翅・6本の脚・触角・翅脈）を個体ごとに配置する。姿勢は速度から、羽ばたきと個体サイズ差は `src/swarm_sim/cg_animation.py` の決定的な視覚パラメータから決める。質感はオブジェクト座標のプロシージャルノードで付ける（腹部の横帯・胸部の縦縞・微弱なバンプ）。帯の色と周波数は種別プロファイルで管理する。実測テクスチャではなく様式化した模様である。`--camera-scale` でカメラ距離を変えられる（小さいほど寄る）。

種別プロファイルは `src/swarm_sim/species.py` に定義する視覚原型であり、実測値ではない。ハエ型は太い胸部・短い腹・幅広い翅・短い脚、蚊型は細い体・長い腹・細長い翅・長い脚として描き分ける。羽ばたき周波数・振幅も種ごとに変える（`--flap-hz` を指定すれば全種共通で上書き）。既定では `--species-mode mixed` で個体ごとに決定的に割り当てる。軌跡CSVに `species` 列がある場合はそちらを優先する（シミュレーション側の割り当てと描画を一致させる）。

```powershell
# 静止画
blender --background --python scripts/blender_render_flight.py -- `
  --trajectory results/flight/flying_3d/seed0/trajectory.csv `
  --output-dir results/cg-stills --agents 60 --start-step 0 --end-step 24 `
  --stills 0,12,24 --width 960 --height 540

# MP4（BlenderがPNGフレームを描き、ffmpegでエンコードする）
blender --background --python scripts/blender_render_flight.py -- `
  --trajectory results/flight/flying_3d/seed0/trajectory.csv `
  --output-dir results/cg-video --agents 60 --start-step 0 --end-step 47 `
  --width 640 --height 360 --format mp4
```

Blender 5.0 では内蔵の動画エンコードが無いため、MP4化にはffmpegが必要（無い場合はPNGフレームだけが残る）。検証済み環境はBlender 5.0.1。
