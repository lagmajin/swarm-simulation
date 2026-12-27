# 改善マイルストーン

実装は小さな単位で行い、回帰テストと全テストの成功を確認してから反映する。
既存の結果や未追跡ファイルは削除しない。

## M1: Flight実験結果の一貫性

- [x] 出力ファイル置換の途中失敗・中断による結果の混在を明確に検出する。
- [x] predator有効・無効と、置換各段階の失敗を回帰テストする。
- [x] 復旧方法と、同時実行・強制終了時の制限を記載する。

公開中に `.flight-output-incomplete` を作成し、全ファイルの更新が完了した後に削除する。
このファイルが残った場合、CSVとmetadataの世代が混在している可能性があるため、
別の場所の完全なバックアップから出力一式を復元するか、内容を確認して退避してから
マーカーを手動で削除する。マーカーが残る間、同じ出力先への再実行は拒否される。
マーカーは混在を検出するもので、自動復元や複数ファイルの原子的な切り替えは行わない。
公開中の同一出力先への競合は排他的なマーカー作成で拒否されるが、計算中の
重複実行は防止しない。公開中に2本目が開始した場合は既存マーカーを検知して拒否
することを回帰テストで確認する。外部の読込側はマーカーを確認する必要がある。
OSや電源の障害後の永続性は保証しない。

## M2: Flightからソフトプレビューまでの通し検証

- [x] ソフトレンダーで3D実験からPNGまでを通常・predator有効で検証する。
- [x] PNGの存在・形式・寸法を自動検証し、目視確認を不要にする。

Blenderなしで使える`render_flight_preview.py`を追加した。3D mixedとpredator有効の
各3-step実験からstep 3のPNGを生成し、PNGシグネチャ、320×200のIHDR、非空サイズを
自動確認済み。目視は行っていないし、見た目・構図・画質も合格条件にしない。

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

Blender実行ファイルはこの環境にないため、Blender固有のscene構築・出力は引き続き
未検証。Blender経路は任意の高度なレンダー手段であり、M2の完了に不要。

## M3: 実験集計の意味と品質

- [x] tail範囲・欠損値ポリシー・有効サンプル数を各runnerで調査する。
- [x] 意味が一致する処理のみ共通化し、異常な非有限値が隠れないことを検証する。

実装フェーズ:

1. species／predator／leader ablationに、既存tail平均ごとの有限サンプル数を追加。
   spreadとleader centroid距離も対象。NaN混在の平均と件数を回帰テスト。
2. parameter／leader-velocity sweepにも同形式の件数列を追加。従来のstep tailと
   sparse derived-metric tail境界、平均値は維持。
3. waypoint-speed sweepに加え、rebound ablationのイベント相対windowへ件数列を追加。
   rebound windowは従来どおり半開区間`[start, end)`で、非有限値を平均から除外。

各runnerは平均値のポリシーを変更せず、CSVに有効件数を出す。0件の指標は平均がNaN、
件数が0となり、構造上未定義な値（例: leader不在）と、件数のある測定値を区別できる。
件数だけでは非有限値の原因までは分類しないため、原因診断は今後の分析課題。

## M4: ワークフローと仕様の文書化

- [x] 実験・集計・Blender任意経路の手順とCSV仕様をREADMEに整理する。
- [x] 小規模実験から結果確認まで再現できることを確認する。

検証済み: mixedとpredator有効の各3-step／4-agent実験で、metricsはstep 0〜3の4行、
trajectoryは4 agent×4 snapshot=16行、必須列とmetadataを確認。predator.csvは有効
条件のみ存在。両プレビューはPNGシグネチャ正常、320×200、非空。目視はしていない。
