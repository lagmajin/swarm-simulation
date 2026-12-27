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
重複実行は防止しない。外部の読込側はマーカーを確認する必要がある。
OSや電源の障害後の永続性は保証しない。

## M2: FlightからBlenderまでの通し検証

- [ ] 3D実験から静止画までを通常・predator有効で検証する。
- [x] Blenderが利用できない環境で実行可能な検証と手動手順を明記する。

この作業環境では`blender`コマンドが見つからず、`C:\Program Files\Blender
Foundation\Blender 5.0`にも`blender.exe`がない。Blender APIをstub化したCSV・引数・
整合性テストはpytestで実行できるが、実際のscene生成や画像出力は未検証。
Blenderが使えるWindows環境では、リポジトリルートで以下を実行し、両方のPNGが生成
されることを確認する:

```powershell
python scripts/run_flight_experiment.py `
  --config experiments/flying_3d_mixed.json --steps 3 --seed 7 --snapshot-every 1 `
  --output results/smoke-flight
python scripts/run_flight_experiment.py `
  --config experiments/flying_3d_predator.json --steps 3 --seed 7 --snapshot-every 1 `
  --output results/smoke-flight
blender --background --python scripts/blender_render_flight.py -- `
  --trajectory results/smoke-flight/flying_3d_mixed/seed7/trajectory.csv `
  --output-dir results/smoke-render --agents 4 --start-step 0 --end-step 3 `
  --width 320 --height 180 --stills 0,3
blender --background --python scripts/blender_render_flight.py -- `
  --trajectory results/smoke-flight/flying_3d_predator/seed7/trajectory.csv `
  --predator-trajectory results/smoke-flight/flying_3d_predator/seed7/predator.csv `
  --output-dir results/smoke-render-predator --agents 4 --start-step 0 --end-step 3 `
  --width 320 --height 180 --stills 0,3
```

目視確認は合格条件にしない。自動確認する内容は、Blender background modeの終了
コードが0であること、指定stepのPNGが存在して空でないこと、PNGシグネチャとIHDRの
幅・高さが指定値と一致すること。これは出力ファイルの形式・寸法を検証するもので、
画像の見た目・構図・画質は保証しない。実際のBlender実行環境で通常・predator有効の
両方を通した後、M2の最初のチェックを完了にする。

## M3: 実験集計の意味と品質

- [ ] tail範囲・欠損値ポリシー・有効サンプル数を各runnerで調査する。
- [ ] 意味が一致する処理のみ共通化し、異常な非有限値が隠れないことを検証する。

## M4: ワークフローと仕様の文書化

- [ ] 実験・集計・Blenderの手順とCSV仕様をREADMEに整理する。
- [ ] 小規模実験から結果確認まで再現できることを確認する。
