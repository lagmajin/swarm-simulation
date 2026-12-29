# モーショングラフィックス向け群れベイク

Juliaモデルの2D群れ、または真の3D群れを、安定した粒子ID付きXYZ CSVとして保存する。
XYは2D制作、XZ/YZは3Dシーン内の平面配置に使える。

```powershell
julia scripts/bake_motion_swarm.jl results/motion/demo.csv n=300 frames=120 fps=24 substeps=2 seed=17 plane=xz scale=0.1 offset=0
julia scripts/bake_motion_swarm.jl results/motion/demo3d.csv dimension=3 n=300 frames=120 fps=24 seed=23 depth=80 scale=0.1
julia scripts/bake_motion_swarm.jl results/motion/long.csv frames=24000 chunk_frames=120 resume=true seed=17
# 処理が中断した場合は同じコマンドを再実行し、最後のcheckpointから続行する
julia tests/test_motion_bake.jl
julia tests/test_bake_motion_cli.jl
julia tests/test_checkpoint_process_restart.jl
```

`dimension=3` では周期的な3D箱（width×height×depth）で方向ベクトルを整列させる。
座標と方向は三成分とも単位系のまま出力する（scaleは座標のみ）。
3Dターゲット追従は `target_x,target_y,target_z,turn_rate` で指定できる（`plane` は不可）。
周期境界の最短方向へ、最大旋回角 `turn_rate*dt` だけ方向を回転させる。
3Dの `noise` は各simulation stepで方向ベクトルに加える軸ごとのGaussian成分の標準偏差で、
2Dの角度ノイズとは意味・尺度が異なる。

出力: `frame,time_seconds,id,x,y,z,dir_x,dir_y,dir_z`。
frameは0始まり、idは1始まり。方向ベクトルは単位長。
初期状態も1フレームとして含み、120 frames/24 FPSなら最終時刻は119/24秒。
方向をインスタンスの向きに使う際は、取り込み先の前方軸に合わせる。

CLIは`chunk_frames`（既定120 frame）ごとに`<output>.partial`へ出力し、
`<output>.checkpoint`へsim状態・次frame・設定fingerprint・chunk hashを保存する。
`resume=true`で同じ出力先・同じ設定を指定すると、checkpoint以降を再開する。
checkpointより後ろのpartial末尾は切り捨て、checkpoint済みchunkの内容・設定・frame範囲が
合わなければ拒否する。完了時のみpartialを最終CSV名へ移す。ディスク容量を空ける場合は
partialとcheckpointを一緒に退避し、片方だけを残さないこと。
checkpointはJulia `Serialization`形式で、信頼できるローカルファイルだけを読み込むこと。
Julia/コード版をまたぐ互換性は保証しない。OSクラッシュや電源断に対するfsync保証もなく、
同じ出力先への並行実行もサポートしない。CLI以外のAPIはインメモリ状態の分割のみをサポートする。

## CSVプレビューの大容量データ

プレビューはWorker内で`File.stream()`を走査し、全frameの時刻・byte offset・byte lengthだけを
3列の`Float64Array` indexに記録する。粒子データは全行保持せず、scrub/playbackで選択frameの
`File.slice()`だけ読み込んでpacked `Float64Array`にする。直近3 frameをprefetch/cacheする。
WorkerはID整合性と全frame boundsをstreaming scan時に検証する。メインスレッドでは
ファイル全体の文字列分割も粒子ごとの9数値配列保持もしない。
別ファイル選択時は前のworkerをterminateする。

Chromiumで`n=40, frames=800`（各32,000 point rows）の2D/3D bake CSVを測定した。
2Dは3,373,002 bytes、3Dは4,320,578 bytes。旧パーサー（commit `9769cc5`）の
2D heap snapshotではCSV外部文字列約3.37 MB、point配列要素約2.71 MB、配列wrapper約0.52 MBが
増加した。中間のpacked全frame版（commit `74d63fc`）では800個のFloat64Array backing storeが
合計1,536,000 bytes（800×40×6×8）、retained heap増加は約1.82 MBだった。

3D測定では旧パーサーの同期parseが約58.6 ms、最大requestAnimationFrame間隔が約50 ms。
中間packed版ではparseをメインスレッド外へ移し、最大間隔は約16.7 ms。3D retained heap増加は
約1.77 MB。これらはこのChromium環境・単一runの観測値であり、性能保証ではない。
検証コマンド: `julia scripts/bake_motion_swarm.jl docs/preview-bench-2d.csv n=40 frames=800 fps=24 seed=51 noise=0.2 chunk_frames=100`
および dimension=3 の同等設定。ベンチCSVはコミット対象に含めない。
両CSVでframe 799へのscrubとCanvas更新を確認し、別途Worker経由のCRLF正常CSV・
重複ID CSVも検証（slice値一致、正常frameはpacked Float64Array、重複はエラー）。

さらに大きな`n=100, frames=2000`（各200,000 point rows）でも測定。2D CSVは
20,942,339 bytes、3Dは27,164,120 bytes。workspace内CSVをstream scanし、2D/3Dのindex構築は
368/439 ms、初回frame slice読込は13/3 ms。`performance.memory`増加は1.0/1.0 MB未満。
3D heap snapshotのJSArrayBufferDataは計62,400 bytes（index 48,000 + 3 cached frames 14,400）。
20点scrubのp95は1.8/4.5 ms、最大9.7/6.7 ms。24 FPS playbackでframe 24まで約1.02秒、
最大requestAnimationFrame間隔16.8 ms。両方ともframe 1999まで表示し、コンソールエラーなし。

この規模では問題を観測しなかった。残る制約はCSV全体の再走査時間、frame数に比例するindex
（24 bytes/frame）、選択frame sliceのI/Oとprefetch遅延。240分・24 FPSならindexは約8.29 MB
（345,600×24 bytes）となり、全point payloadを保持する旧版より大幅に抑えられる。
scrub測定は20個の均等に離れたframeを逐次読込した単一runで、ランダム連続操作や低速ストレージ、
より大きいagents数の限界は未検証。
追加測定コマンド: `julia scripts/bake_motion_swarm.jl docs/preview-bench-long-2d.csv n=100 frames=2000 fps=24 seed=77 noise=0.1 chunk_frames=200`
および`dimension=3`の同等設定。ベンチCSVは削除しcommitに含めない。

### 500 agents・遅延条件の追加測定

`n=500, frames=1200, fps=24, seed=91, noise=0.1, substeps=2`で追加測定。
2D/3D CSVは63,778,525 / 81,751,408 bytes。通常条件のindex構築は735/816 ms、
初回frameは10.5/5.2 ms、20点scrub p95は4.2/4.3 ms、heap増加は約1.5/1.4 MB。
両方ともframe 1199まで表示し、最大rAF間隔は16.8 ms。

低速ストレージ相当の遅延試験ではWorkerの各stream chunk間に4 ms、各frame sliceに40 msを
実験用に加えた（実機ストレージ測定ではない）。index構築は847/954 ms、初回frameは52/43 ms。
20点scrub p95は44.1/44.4 ms（最大44.5/44.9 ms）。3-frame prefetch/cacheが暖まった状態での
24 FPS再生はframe 24まで約1.05秒、最大rAF間隔16.8 msで、指定時刻への追従を保った。
heap snapshotのArrayBuffer backing storeは各100,800 bytesで、index 28,800 bytes
（1200×3×8）と最大3 frame cache 72,000 bytes（3×500×6×8）の合計に一致。

この試験では500 agentsでもindex・frame payloadの常駐量は小さく、主な低速I/O影響は
cache miss時のscrub待ち（約44 ms）だった。遅延は固定値の合成で、実際のHDD/ネットワーク
ファイルの帯域・seek競合を再現しない。4K以上のagent数、より多い同時scrub要求、実機低速媒体は
未検証。ベンチCSVは削除しcommitに含めない。

### 4K agentsのプレビュー測定

`n=4096, frames=120, fps=24, seed=103, noise=0.1`の2D/3DをChromiumで測定。
CSVは52,229,152 / 66,921,907 bytes。index構築は486/544 ms、初回frame読込は10.4/12.7 ms。
20点scrubのp95は14.4/16.7 ms（最大15.5/17.5 ms）。frame 24までの再生は1.00/1.01秒、
最大requestAnimationFrame間隔は16.8 ms。どちらも4,096 pointsでframe 119まで表示、
コンソールエラーなし。

`performance.memory`のheap増加は2D約2.3 MB、3D約7.1 MBだったが、GC等の影響があるため
heap snapshotのbacking storeを別に確認。両方ともJSArrayBufferDataは592,704 bytesで、
index 2,880 bytes（120×3×8）と3 frame cache 589,824 bytes
（3×4096×6×8）の合計に一致した。
未cacheの18 frameを`Promise.all`で同時要求したところ、全frameで粒子数は正しく、
完了は2D 59.6 ms / 3D 89.5 ms。cache上限は3 frame（589,824 bytes）のまま。

120 frameは5秒分の短い測定であり、長尺4K bakeの総CSVサイズ・scan時間・継続scrub負荷は
未検証。今回の同時要求はframe読込の並列呼出し試験で、実際のポインタ入力イベントや
低速媒体との組合せではない。ベンチCSVは削除しcommitに含めない。

### 4K agents・長尺CSV

`n=4096, fps=24, seed=109, noise=0.1`で、2Dは1,200 frames（50秒）、3Dは900 frames
（37.5秒）のCSVをプレビュー測定した。2Dは526,055,415 bytes、3Dは505,041,014 bytes。
2D/3Dのstream scanは4.70/3.89秒、初回frameは16.7/12.7 ms。20点scrub p95は
13.9/14.5 ms（最大14.8/14.9 ms）。再生はframe 24まで1.008/1.013秒で、2Dの最大rAF間隔は
16.8 ms。どちらも選択frameを4,096 pointsとして表示し、ブラウザconsole errorなし。

`performance.memory`のheap増加は再測定で約6.1/4.3 MB。heap snapshotのArrayBuffer backing storeは
2D 618,624 bytes（1,200×3×8のindex 28,800 + 3-frame cache 589,824）、
3D 611,424 bytes（900×3×8のindex 21,600 + 同cache 589,824）で計算と一致。
3Dの1,200-frame版（674,687,152 bytes）はbrowser workspace fetchが失敗し、preview測定できなかった。
そこで3Dは900 framesに短縮して計測できた値を記載した。これはプレビューアプリのCSV parse失敗ではなく、
ブラウザへのworkspaceファイル受け渡し時点の失敗。実際の許容上限は特定できていない。
この検証では長尺4Kでもframe sliceは軽く、scan時間とworkspaceから大容量ファイルを渡す経路が
先に制約となった。ベンチCSVは削除しcommitに含めない。

後続確認として、3Dの1,200-frame CSVをframe 600の行境界でraw binary 2分割
（335,948,045 / 338,739,107 bytes）し、ブラウザで各partをfetch後にBlob/Fileとして連結した。
再構成した674,687,152-byte fileは全1,200 framesをscanしframe 1199を表示できた。
scanは5.42秒、初回frame 12.4 ms、均等20点scrub p95 15.0 ms（最大15.9 ms）。
その後3秒間、requestAnimationFrameごとにslider inputを送り続けるscrub（180 input、
prefetch込み360 frame request）の応答p95は6.2 ms、最大6.7 ms。20秒再生はframe 479
（19.96秒）まで進み、最大rAF間隔16.8 ms。JSArrayBufferDataは618,624 bytesで、
1,200-frame index 28,800 bytesと3-frame cache 589,824 bytesに一致した。
console errorなし。分割は受け渡しのためだけで、連結後の本体preview parserに変更は加えていない。

### 実SATA SSD・4K 3D持続I/O試験

このWindows環境にはHDDがなく、作業用X:はNVMe、V:は物理disk 2のEDILOCA ES580E SATA SSD
（NTFS）。同じ4,096-agent/1,200-frame 3D CSV（670,840,283 bytes）をV:に生成し、
一時HTTP range bridgeからWindows `FILE_FLAG_NO_BUFFERING`でSATAファイルを読む試験Workerへ渡した。
range sliceも同じunbuffered SATA readを通し、OSファイルcacheの再利用を避けた。
これはpreview parser/drawと同じWorker処理を保ち、Fileの供給元だけ実SATA rangeにした測定用adapter。
製品HTMLは変更していない。

全CSV scanは4.54秒。連続scrubは3秒間180 slider input、prefetch込み329 range requestsで、
response p50/p95/maxは11.1/16.5/30.7 ms。3-frame cacheは589,824 bytesを維持。
その直後の全長再生はframe 0から1199まで進み、CSV time 49.958秒地点で正常終了。
最大rAF間隔16.8 ms。最終JSArrayBufferDataは618,624 bytes
（index 28,800 + 3-frame cache 589,824）、pending requestなし。

同時に採ったV: PhysicalDisk counterは60秒間で42 active samples。active時の平均read帯域は
30.04 MB/s（scrub時peak 119.9 MB/sを含む）、平均read latency 2.154 ms。
再生後半のread rateは約24.6–25.9 MB/s、約23.4–24.7 reads/s。これはHDDではなくSATA SSDの
実測で、デバイス・Windows・Chromeの他負荷や個体差を含む単一run。browserにtest用HTMLを
localhostで表示した際のfavicon 404が2件あったが、preview Worker errorはなく、最終frameまで完走。

### 実SATA SSD・連続3ラウンド

同じSATA上のCSVを再利用し、各ラウンドで3秒/180 inputの連続scrub後にframe 0から1199まで
約50秒再生するテストを3回連続実行（計約150秒再生、9秒scrub）。3回とも最終frame
（49.958秒）まで到達、pending request 0。各再生時間は49.984/49.985/49.985秒、
最大rAF間隔は各16.8 ms。scrubはprefetch込み348/348/357 requestsで、p95は
14.8/14.5/13.2 ms、最大は30.5/31.9/34.7 ms。

各ラウンド後のheap snapshotでArrayBuffer backing storeは毎回618,624 bytes、
cacheも589,824 bytes（3 frames）で一定。`performance.memory`のround end値は
6.63/9.45/3.35 MBと上下し、単調増加は観測しなかった。V: PhysicalDisk counterを約180秒
採取し、active 128 samplesの平均read帯域27.81 MB/s、peak 126.2 MB/s、平均read latency
2.001 ms、平均36.39 reads/s。preview Worker errorなし。test用localhost pageのfavicon 404は1件。
これは同一CSV・同一SSD・単一sessionの3反復で、長期間の製品運用やHDDの結果を保証しない。

### Google Drive mountの書込可否probe

別媒体候補のG:（Google Drive mount）は論理disk情報で15 GB total、約254 MB freeと報告された。
ただし実測用の4K/200-frame bakeはCSV本体を作れず、0-byte `.partial`だけが残った。
同じ専用test directoryでの小さなwrite/read probeもWindowsから「There is not enough space on the disk」
で失敗したため、Drive mountをread/write可能なbenchmark媒体とは確認できなかった。
これは保存容量表示と書込API結果が一致しない状態で、Google Driveのremote容量・同期状態・file-system
制約のどれかはこの環境から判別できない。追加でmount直下の4 directory entryに小さな一時dir/write
probeを試したが、1箇所は同じdisk-full、2箇所はdirectory create時に`Incorrect function`、
残り1箇所はmount上で作成不可。probe用dir・partialは削除した。CSV uploadやscrub/playback測定は
行っていない。使用可能な別媒体としてはユーザー側でG:の書込可能状態を回復するか、別の低速媒体を
接続する必要がある。

### 連続scrub request coalescing

既存slider handlerは各`input`ごとに`showFrame()`を呼び、`pendingFrames`に別indexのrequestを
そのまま積んでいた。4K 3D・120 framesの測定CSV（66,958,574 bytes）で、Workerへのframe
postMessageをtest-onlyに500 ms遅らせ、3秒/180 inputを送ったところ、pending peak 21、
scrub終了後のdrainに1.02秒かかった。これは実媒体遅延ではなく、dispatch delayを注入した
stress条件。

slider操作をsingle-flightにして、読込中は最新target indexだけを保持し、次の読込完了後に
そのtargetへ進むよう変更。manual scrub中は先読みを止め、initial draw/playbackのprefetchは維持。
同条件の再試験は181 input（最後にframe 119を明示）でpending peak 1、latest-target slotは1、
drain 640 ms、frame 119表示、pending 0。通常playbackは4.987秒でframe 119まで完走し、
最大rAF 16.8 ms、pending peak 1。ArrayBuffer backing store 592,704 bytes
（120-frame index 2,880 + 3-frame cache 589,824）で一致、console errorなし。
これで長時間scrub時の未処理request蓄積を防ぐが、単一の極端に遅いframe read中は最新target表示も
そのread完了まで待つ。CSV・stress delayは削除し、delay injectionは製品コードに含めない。

### Scrub / play / Worker競合の確認

CSV切替では4K scrub requestを700 ms遅らせている間に1-agent/3-frame CSVへ実ファイルinputを切替。
新CSVはframe 0まで表示され、agents=1、points=`[10,20,30,1,0,0]`、pending 0、
queued target null、draining false。遅延していた旧Worker responseの到着後も新CSV表示は変化しなかった。
新Worker開始後に旧Workerの`onerror` handlerを遅延発火させても、新Workerはaliveで新CSV表示を維持。

再生開始では4K frame 60のscrub中にtarget 90をqueueしてPlayを押す試験を実施。
Playはin-flight scrubのsettleを待ってframe 60から開始し、1.2秒間の観測でframeは60→88、
それより前へ巻き戻らなかった。Worker failureではframe 2のrequest中にWorkerをterminateし、
登録済み`onerror` handlerへsynthetic failureを渡した。pending mapとrequest mapは0、
queued target null、draining false、worker nullとなり、エラーstatusを表示。
同じWorker failureとPlay waitの同時ケースでも、drain promiseが解決した後にPlayはworker nullを
検出し、running falseのままだった。
その後2-agent/4-frame CSVへ切り替えてframe 3（12 point values）まで再読込できた。
全ケースでbrowser console errorなし。Worker failureはhandler-pathを注入した検証であり、
自然発生するOS/browser crashの全パターンを網羅しない。

追加の連続注入では、A CSVのscrub drain中（pending 1、drain promiseあり）にB、続けてC CSVを
同一task内で切替。Cのframe 0（3 agents）だけが表示され、A/B Workerの遅延errorを後から発火しても
current Worker identityはCのまま。次にCでscrub drainを開始し、pending中にC Worker failureを注入。
pending/requestByFrameは0、queue null、drain promise解決、Worker nullとなった後、Aへ再切替して
frame 0（2 agents）まで回復。最終的にpending/requestByFrame 0、queue null、draining false、
drain promiseなし、current Worker alive、console errorなし。競合試験のCSV内容はページ内で生成し、
ファイル追加なし。

### 高頻度・長遅延scrub反復

4K 3D・120-frame CSV（66,668,720 bytes）で、実ブラウザのrequestAnimationFrameごとにslider
`input`を発火する3反復を実施。各反復2.4秒（約60 Hz、144–145 input）、Workerのframe
dispatchに試験時のみ1.2秒の遅延を注入した。forward / reverse / oscillatingの順で実行し、
各反復の最後にendpointを指定してdrain完了を待った。

各反復でpending peak=1、latest-target slot peak=1。drainはforward 1,283 msでframe 119、
reverse 1,233 msでframe 0、oscillating 1,250 msでframe 119に到達。各回の終了時にpending 0、
queue null、draining false、drain promiseなし。scrub後の通常再生は4.995秒でframe 119まで完走、
最大rAF 16.8 ms、pending peak 1。最終cacheは3 frames / 589,824 bytes、console errorなし。
1.2秒遅延は合成stress条件で、実媒体の遅延値ではない。stress CSVは測定後に削除した。

### ローカル媒体でのscrub / 全長再生サイクル

合成dispatch遅延を使わず、作業領域のX:上に生成した4K 3D・120-frame CSV
（66,997,182 bytes）で、1秒のreverse scrub（requestAnimationFrameごと、約60 Hz）と全長再生を
3回交互に実施。scrubは各回61 input、1,018–1,026 ms、pending peak 1。続く再生は
4,982 / 4,983 / 4,983 msで全てframe 119まで完走し、pending peak 1、最大rAF 16.8 ms。
各回終了時にpending 0、queue null、draining false、cache 3 frames / 589,824 bytes。
さらに最後のscrub単独確認では62 input、1,017 msで指定frame 0を表示し、pending 0。

ページの`performance.memory.usedJSHeapSize`はサイクル後7,090,640 bytes、追加scrub後
6,161,043 bytes。heap snapshotのArrayBuffer backing storeは592,704 bytes
（index 2,880 + cache 589,824）で、cache外の増加は観測しなかった。これらのheap値は
GC時点で変動する単一sessionの観測であり、長時間運用の漏れなしを証明するものではない。
console errorなし。CSVは試験後に削除。測定はX:のworkspace媒体に限り、他の物理媒体の性能は示さない。

### 別物理ディスクでの比較反復

Get-Partition / Get-Diskで、workspace X:はNVMe EDILOCA EN600Pro（Disk 4）、V:はSATA EDILOCA
ES580E（Disk 2）と確認。V:上の試験専用CSV（66,996,570 bytes）をローカルHTTP range経由で
Chromiumへ読み込み、受信に572 ms（約117 MB/s相当）。これはHTTP転送を含む単一ファイルの
読み込み時間で、持続ディスク帯域のベンチマークではない。

V:でも同じ4K 3D・120-frameデータのreverse scrub / 全長再生を3サイクル実施。各scrubは61 input、
1,015–1,017 msでframe 0へ到達、pending peak 1。各再生は4,983 / 4,983 / 4,984 msでframe 119まで
完走、pending peak 1、最大rAF 16.8 ms。終了時はpending 0、request map 0、queue null、
draining false。heap-used sampleは2,477,795–8,906,368 bytesの範囲で上下し、完了時heap snapshot後は
1,469,325 bytes。ArrayBuffer backing storeは592,704 bytes（index + 3-frame cache）でX:試験と一致。
V:側のサイクル中にJavaScript実行エラーは発生せず（先行する別portの転送probe失敗ログは除く）。
これはX: NVMeとV: SATAの単一Chrome sessionでの短い比較に限り、媒体一般の性能差を結論づけない。
V:試験CSVと一時HTTP serverは試験後に削除した。

### 再利用可能なpreview benchmark runner

`docs/preview-benchmark.js`を追加。通常のpreview UIはrunnerを読み込まない。
CSVを読み込んだidle状態でDevTools consoleから次のloaderを一度実行し、続けてbenchmarkを呼ぶ:

```js
await new Promise((resolve, reject) => {
  const script = document.createElement("script");
  script.src = "./preview-benchmark.js";
  script.onload = resolve;
  script.onerror = reject;
  document.head.append(script);
});
await window.runPreviewBenchmark({
  cycles: 10,
  durationMs: 1000,
  patterns: ["reverse", "forward", "pingpong"],
  workerDelayMs: 0
})
```

runnerはrequestAnimationFrameごとにslider inputを送り、scrub drain後に毎回全長再生する。
返り値はper-cycle input/drain/playback時間、target到達、pending/queue peak、rAF間隔、
heap-used samplesと最終cache/request stateを含む。`workerDelayMs`は任意のsynthetic stress knobで、
0ならWorkerを遅らせない。推定実行時間が5分を超える設定は拒否する。CSVや結果ファイルを自動生成・
保持せず、外部benchmark依存も追加しない。
比較時は同じCSV・browser・window foreground状態で実行し、合成遅延を使った結果と実媒体の観測を
混同しない。

Runner smoke testは128-agent / 12-frame CSVで実行。3 cycles、200 ms scrub、reverse/forward/pingpong、
80 ms synthetic frame delayで、各scrub targetは0/11/0に到達、scrub pending peak 1・queue peak 1、
各再生はframe 11へ到達し、最終pending/request map 0・queue null・draining false。
delayありplaybackのpending peakは2（通常frame request + prefetch）を返すことも確認。
delayなしreverse 1-cycleでもframe 0→全長再生frame 11、pending peak 1、console errorなし。
`node --check docs/preview-benchmark.js`と`git diff --check`は成功。smoke CSVは削除済み。

同じrunnerを4K 3D・120-frame CSV（66,889,706 bytes、4096 agents、seed 241）で遅延注入なし、
3 cycles、1秒 scrub、reverse/forward/pingpongで実行。各回61 input、input phase 1,016.4 / 1,016.5 /
1,016.8 ms、drain 0 ms。scrub frameは0/119/0に到達し、pending peakは全回1、queue peakは全回0。
各playbackは4,982.9 / 4,981.5 / 4,983.6 msでframe 119に到達、playback pending peak 1。
最大rAF gapは16.8 / 32.7 / 16.8 ms。heap-used sampleは1,903,224–48,497,690 bytesと上下し、
単調増加ではなかった。最終pending/request map 0、queue null、draining false、worker alive。
heap snapshotのArrayBuffer backing storeは592,704 bytes（index 2,880 + 3-frame cache 589,824）で、
console errorなし。これは3-cycle単一sessionで、GC timingを含むheap-used値だけから長期漏れは判定しない。

### 4K runner中のreload / 再開

4K 3D・120-frame CSV（66,776,490 bytes、seed 269）でrunner実行中に同じpreview URLへ再ナビゲート。
8秒の合成frame-read delayを使ったscrub中はpending 1、queued target 113、draining trueを確認してから
reload。新documentではrunner未ロード、frame indexなし、Workerなし、pending/request map 0、queue null、
draining/running false、slider disabledに戻った。次に遅延なしplaybackを開始しrunning=trueを確認して
reloadした場合も同じfresh stateになった。

両reload後に同じCSVを再ロードし、runnerを再ロードして動作確認。playback中reload後の回復試験は
2 cycles（reverse/forward、200 ms scrub）で両方frame 119まで再生。scrub中reload後も1 cycle reverseで
frame 0へscrub後frame 119まで再生した。各回pending peak 1、終了時pending/request map 0、
queue null、draining false、Worker alive。console errorなし。CSV file selectionはreloadで失われるため、
再開にはCSVを再選択（この検証では同じCSVを再fetch）する。これは同一Chrome tab内のページ再生成で、
browser process crash/restart recoveryを検証したものではない。

### 別ブラウザーprofileでのrunner再実行

Google Chrome実行ファイルは環境に見つからなかったため、既存Edgeとは別のuser-data-dirを持つ
headless Microsoft Edge 159.0.4402.78（拡張無効）をremote debugging経由で起動し、別sessionとして検証。
CDP file inputで4K 3D・120-frame CSV（66,850,369 bytes、seed 281）をロードし、
runnerを3 cycles、500 ms scrub、reverse/forward/pingpong、Worker delay 0で実行。
各回31 input、scrub target 0/119/0、pending peak 1、queue peak 1/0/0、drain 16.8/0/0 ms。
playbackは4,983.7 / 4,965.3 / 4,983.5 msで全てframe 119、playback pending peak 1、
ArrayBuffer cacheは3 frames / 589,824 bytes。最終pending/request map 0、queue null、draining false、
Worker alive、CDP exception/console errorなし。

このheadless Edge環境の`performance.memory.usedJSHeapSize`は全sampleで10,000,000 bytesに固定され、
heap trendの判別に使えなかった。従ってseparate-profile runではrequest/cache stateを比較対象とし、
heap値を精密なメモリ比較として扱わない。Chrome未導入のためEdge Chromiumを代替使用した結果であり、
Google Chrome固有の挙動を確認したものではない。profile、server、CSVは試験後に破棄した。

### 独立profileでのmalformed CSV recovery

Chromeは再確認でもPATH・標準install path・App Pathsに見つからなかったため、Edge 159の新規profileを
3つ使い、異なるmalformed CSVを先にloadした後で4K valid CSVへ復帰する試験を実施。invalid caseは
wrong header（56 bytes）、frame gap（89 bytes）、NaN coordinate（66 bytes）。それぞれ30–32 msで
期待したvalidation statusになり、Worker null、frame indexなし、pending/request map 0、queue null、
draining falseを確認。

各profileでvalid 4K 3D CSV（4096 agents / 120 frames / 66,886,374 bytes）へ置換すると
603–644 msでframe 0まで再index。続くforward scrub / playbackは全sessionでframe 119に到達し、
playback 4,980.5–4,983.3 ms、pending peak 1、終了時request state 0。CDP明示GC後のusedSizeは
3 sessionすべて673,360 bytes、backingStorageSizeは616,881 bytes。runner終了時cache 3 frames /
589,824 bytes、Worker alive、CDP exception / console errorなし。invalid dataからの復帰後にも
stale indexやrequestの残留を観測しなかった。headless Edgeの`performance.memory`は10,000,000 bytes固定。
これは検証した3種類の入力形式エラーに限り、任意のI/O障害やGoogle Chrome固有挙動は含まない。
test CSVとprofileは削除した。

### Background tabからのscrub / playback復帰

3つの新規Edge profileで4K 3D・120-frame CSV（66,751,957 bytes、4096 agents）をloadし、
各sessionでscrub中とplayback中に別tabへ切替えて1.8秒background化、その後preview tabへ復帰。
scrub phaseはreverse 1秒・Worker frame delay 1.2秒。backgroundへ移る直前はpending 1、queued target
115/115/117、draining true。hidden中もpendingは1の上限内。復帰後scrub target 0へ到達し、
drainは16.6 / 1,989.1 / 2,429.3 ms。background中のrAF throttlingでinput phaseが1.84–1.86秒に延びた。

続くforward playbackはrunning=true・frame 0でbackgroundへ移し、visible復帰後は全sessionでframe 119まで完走。
playback durationは4,966.6–4,983.9 ms、background suspendを含む最大rAF gapは1,816.4–1,832.7 ms。
resume後pending peak 1、最終pending/request map 0、queue null、draining/running false、
Worker alive、cache 3 frames / 589,824 bytes。3 profileともvisibility eventはvisible→hidden→visibleを記録し、
CDP exception / console errorなし。`performance.memory.usedJSHeapSize`は10,000,000 bytes固定で、
このworkloadではheap trend比較に使えない。これはheadless Edgeのbackground tab切替であり、
OS suspend・browser crash・Google Chrome固有挙動を示さない。CSVとprofileは試験後に削除した。

### Viewport / projection churn中の4K playback

3つの新規Edge profileで4K 3D・120-frame CSV（66,917,768 bytes）をloadし、2-cycle runner
(reverse / forward、500 ms scrub、delay 0)の進行中にviewportを640×480から3840×2160まで6サイズで
往復変更。各sessionで96回のresize eventとXY/XZ/YZ plane changeを交互に発生させ、
最大canvas backing areaは5,745,600 pixels（DPR 1）。

全6 playbackはframe 119まで完走、scrub targetは0/119。scrub pending peakとplayback pending peakは
各cycle 1、queue peak 0–1、drain 0–46.9 ms。playback時間4,965.3–4,992.4 ms、最大rAF gap
16.8–32.7 ms。終了時pending/request map 0、queue null、draining/running false、Worker alive、
cache 3 frames / 589,824 bytes。CDP explicit GC後usedSize 678,936–679,808 bytes、
backingStorageSizeは全profile 616,915 bytesに戻った。`performance.memory`は10,000,000 bytes固定。
CDP exception / console errorなし。profileとCSVは試験後に削除した。このheadless Edge workloadは
viewport・plane変更中の描画復帰を検証し、GPU pressureやChrome固有挙動は対象外。

### Playback中のdevice scale factor反復

新規Edge profileを3つ作成し、4K 3D・120-frame CSV（66,609,586 bytes、4096 agents、12 fps）をload。
forward playbackの実行中に1280×720 viewportを保ったままDPRを1 / 1.25 / 1.5 / 2 / 2.5 / 2 / 1.5 /
1.25 / 1の順で8周、各profileで72回変更した。全sampleでcanvas backing width/heightは
CSS client size × 実測DPRとの差が1 pixel以内。最大backing areaは3,906,000 pixels、
RGBA 4 bytes/pixel換算の推定surface sizeは15,624,000 bytes（GPU使用量の実測ではない）。

3 playbackは9,932.3–9,933.6 msでframe 119まで完走。pending peak 1、終了時pending/request map 0、
queue null、draining/running false、Worker alive、cache 3 frames / 589,824 bytes。
CDP exception / console errorなし。これはheadless Edgeのdevice metrics emulation上のcanvas sizing試験で、
実モニター切替時のOS compositor / GPUメモリ挙動やChrome固有動作を保証しない。
profileとCSVは試験後に削除した。

### Scrub drain待ち中のplayback開始

3つの新規Edge profileで4K 3D・120-frame CSV（66,868,924 bytes、4096 agents）をloadし、
frame Worker responseを120 ms遅延。frame 0からtarget 80へscrubし、pending 1・draining trueの間にPlayを押した。
3 sessionともscrub中にrunningへ先行遷移せず、scrub drain完了後にframe 80・pending 0・queue nullで再生開始。

再生は1,831.5–1,867.0 msでframe 119まで完走。表示requestとprefetchを含むpending peak 2、
最大rAF gap 16.8 ms。終了時pending/request map 0、queue null、draining/running false、Worker alive、
cache 3 frames / 589,824 bytes。CDP exception / console errorなし。
これは遅延Worker応答中にPlayを開始するscrub/playback境界のheadless Edge試験であり、
Chrome固有挙動や実機のI/O遅延は対象外。CSVとprofileは試験後に削除した。

### 2D bakeのzero-extent projection

3つの新規Edge profileで2D 4K bake（4096 agents / 120 frames / 51,846,503 bytes）をload。
CSV indexのz boundsは各sessionで[0, 0]。XY / XZ / YZの各planeを選び直してcanvasをrenderし、
各projectionでalpha付きpixelを検出。zero-extent軸を含むXZ/YZでも描画は非空で、finite boundsを維持した。
XYの可視pixel数はframe 0で72,475、frame 119で46,783。XZ/YZはそれぞれ3,327–3,331 / 3,323–3,330。

再生中に3 projectionを計30回切替えても3 session全てframe 119まで完走（4,977.5–4,982.3 ms）、
pending peak 1。終了時pending/request map 0、queue null、draining/running false、Worker alive、
cache 3 frames / 589,824 bytes。CDP exception / console errorなし。
pixel countはcanvasに何らかの描画があることの検査で、見た目の品質やGPU経路の証明ではない。
これはheadless Edgeでの2D degenerate-axis preview検証であり、Chrome固有挙動は対象外。
profileとCSVは試験後に削除した。

### 全frame random-accessによるcache churn

新規Edge profileを3つ作成し、4K 3D・120-frame CSV（66,891,199 bytes、4096 agents）をload。
seed 374/375/376で生成した異なる決定論的順列により全120 frameを1回ずつscrubし、同じ順序を逆走、
その後frame 0/29/59/89/119を再訪した。各sessionのforward/reverse sweepは2.44–2.51秒。

全sessionでcache peakは3 frames / 589,824 bytes、pending requestとframe request mapのpeakは各1。
5 anchor frameのFloat64 payload hashは初回と再訪で全て一致し、cache eviction後も再読込内容が安定。
続くforward playbackは4,965.4–4,967.5 msでframe 119まで完走。終了時pending/request map 0、queue null、
draining/running false、Worker alive、cache上限3 frames。CDP明示GC後usedSize 675,988–676,116 bytes、
backingStorageSizeは全profile 616,881 bytes。CDP exception / console errorなし。
headless Edgeの`performance.memory`は固定値のためこの測定では採用せず、Chrome固有挙動や長期上限は保証しない。
試験CSVとprofileは削除した。

### CSV scan中の連続file replacement

3つの新規Edge profileで、CSV索引中にA→B→Cとファイルinputを切り替える競合を検証。
Aは4096 agents / 120 frames / 66,810,709 bytes、Bは1024 / 60 / 8,303,931 bytes、
Cは3072 / 100 / 41,669,214 bytes。3 profileとも各change handlerが始まりframe index未確定の間に
次のfileを選択でき、load generationは1→2→3と進行。切替時のpending/request mapは毎回0。

最終Cだけが選択状態に残り、100 frames・3072 agentsとしてindex後frame 0を表示。
1.2秒待機後もgeneration 3、Cのbyte size・indexが維持され、現行Workerはalive。古いscan結果の遅着による
上書きは観測しなかった。続くplaybackは全sessionでframe 99まで到達（4,133.2–4,134.0 ms）、
pending peak 1。終了時pending/request map 0、queue null、draining/running false、Worker alive、
cache 3 frames / 442,368 bytes。CDP exception / console errorなし。
これは独立headless Edge profileでのscan cancellation / stale completion競合試験であり、
Chrome固有挙動や任意のI/O失敗は対象外。3 CSVとprofileは試験後に削除した。

### Scan中にfile inputをclearした後のrecovery

新規Edge profile 3つで4K CSV（4096 agents / 120 frames / 66,802,655 bytes）のscan開始中に
file input valueを空にしてchange eventをdispatch。初回試験では全profileでWorker終了・indexなし・
pending/request 0・controls disabledまで清掃された一方、statusだけが「CSV索引中…」に残るUI不整合を確認。
`docs/motion-preview.html`を修正し、file inputが空の場合に「CSVを選択してください」を表示する。

修正後に同じ競合を3 profileで再実行。clear後はgeneration 2、file count 0、Worker false、
frame indexなし、pending/request 0、queue null、draining/running false、controls disabled、
未選択案内表示を確認。その後同じ4K CSVを再選択するとgeneration 3で120 frames / 4096 agentsへ復帰し、
全sessionでframe 119まで再生。終了時pending/request 0、queue null、Worker alive、
cache 3 frames。CDP exception / console errorなし。これはheadless Edgeのclear-change eventによる検証で、
file chooserのOS固有動作やChrome固有挙動は対象外。test CSVとprofileは削除した。

### 最小frame-countのpreview boundary

Edge 159の独立profileを3つ用意し、128-agent CSVの1 / 2 / 6 framesを各profileでload。
1-frame入力はslider max 0・slider enabled・Play disabledでframe 0を保持し、誤clickでも再生状態へ入らない。
2-frameと6-frame入力はPlay enabled、slider maxは1 / 5。playbackはそれぞれframe 1まで50.2 ms、
frame 5まで216.6 msで完了した。

全caseで終了時pending/request map 0、queue null、draining/running false、Worker alive、
CDP exception / console errorなし。2-frame cacheは2 frames / 12,288 bytes、6-frame cacheは3 frames /
18,432 bytes。これは1-frame disable境界と短尺playbackのheadless Edge検証で、Chrome固有挙動は対象外。
CSVとprofileは試験後に削除した。

### Pending frame中のplayback stop / restart

3つの新規Edge profileで4K 3D・120-frame CSV（66,942,270 bytes、4096 agents）をload。
frame Worker postを90 ms遅延させ、各profileでplayback start→pending frame request確認→UI stop→request settleを
8回繰り返した。各stop時はrunning true、pending/request map各1。stop後はrunning falseを保ち、
遅延frame responseがsettleするとpending/request map 0、queue null、draining falseへ収束した。
8回とも次のstartへ移行でき、連続停止後に再生状態が勝手に再開することはなかった。

同じ遅延条件のままforward playbackを追加実行し、全profileでframe 119まで完走（5,082.9–5,132.3 ms）。
playback中の表示requestとprefetchを合わせたpending peakは2。最終状態はpending/request map 0、
queue null、draining/running false、Worker alive、cache 3 frames / 589,824 bytes。
CDP exception / console errorなし。これはheadless EdgeでWorker responseが遅い場合のUI stop/restart検証で、
実機I/O遅延の分布やChrome固有挙動は対象外。CSVとprofileは削除した。

### 3つの独立profileでのmulti-session再現

さらに新規user-data-dirのEdge processを3つ順番に起動し、各processで実ファイルinputから同一の
4K 3D・120-frame CSV（66,704,736 bytes、seed 293）を再ロード。各sessionでrunnerを2 cycles、
500 ms scrub、reverse/forward、delay 0で実行した。全6 cyclesでscrub target 0→119、playback frame 119、
pending peak 1。各sessionのqueue peakはreverseで1、forwardで0、drainは16.4/17.0/16.5 msの後に
各forward cycleで0 ms。playbackは4,966.9–4,983.9 ms、最大rAF gap 32.3 ms。
各processの終了時はpending/request map 0、queue null、draining false、Worker alive、
cache 3 frames / 589,824 bytes、CDP/console errorなし。profileを毎回新規作成したため、
前sessionのJS heapやWorker状態は引き継がれない。

`performance.memory.usedJSHeapSize`は依然10,000,000 bytes固定。一方CDP `Runtime.getHeapUsage`は
各sessionでCSV load直後 usedSize 712,568–721,656 bytes、runner後GC前711,920–714,492 bytes、
明示GC後は全session 675,016 bytesに一致。`backingStorageSize`もGC後616,881 bytesで3 session一致
（runner後GC前は2,189,805–2,386,413 bytes）。この値はCDP/Edge headless上の短期sampleで、
他ブラウザーや長時間の上限保証ではない。3 sessionとも新profileからload・run・cleanupまで完了し、
session間の残留pendingやheap増加を観測しなかった。

### 独立profile内でのCSV置換 / playback反復

3つの新規Edge profileそれぞれで4K A（4096 agents / 120 frames / 66,833,734 bytes）をloadし、
旧Workerのframe postを1.5秒遅らせたscrub中（pending 1、queued 118、draining true）にB
（1024 agents / 60 frames / 8,301,928 bytes）へCSV inputを交換。各sessionでBのframe 0表示後、
遅延post timerを発火させても旧Worker identityは置換済み、B Worker alive、pending/request map 0、
queue null、draining falseでB表示を維持した。Bをreverse scrub / playbackした後、同じinputでAへ戻し、
forward scrub / 全長再生を実施。Aはframe 0から再indexし、frame 119まで完走した。

全3 sessionでB playbackは2,481.6–2,482.9 msでframe 59、A playbackは4,966.5–4,982.8 msでframe 119。
A/Bそれぞれのcycleでpending peakは1、終了時map 0。A復帰後cacheは3 frames / 589,824 bytes。
console error / CDP exceptionなし。`performance.memory`は全て10,000,000 bytes固定だが、
CDP明示GC後の`usedSize`は754,604–754,632 bytes、`backingStorageSize`は全session 616,932 bytesで一致。
A playback直後GC前のbacking storageは約30.56 MBからGC後616,932 bytesへ戻ったため、
このsessionで観測した一時配列が解放されることを確認。これはEdge headlessの短期GC観測で、
Chrome固有挙動・長期リーク不存在の保証ではない。各profileと両CSVは試験後に削除した。

長めのrunner sessionとして、別の4K 3D・120-frame CSV（66,819,130 bytes、seed 257）を同じChrome
tab / Workerに読み込み、4-cycle runner callを2回連続実行（合計8 cycles、500 ms scrub、遅延注入なし）。
各回31 input、input phase 506.2–517.6 ms。patternはreverse/forward/pingpong/reverseを2周し、
各scrubは期待target 0/119/0/0へ到達。pending peakは全8回1、queue peakは各batchの最初だけ1、
それ以外0。drainは各batch最初のcycleで16.1 / 17.3 ms、残り6回は0 ms。
再生は全てframe 119まで到達し4,965.9–4,983.5 ms、playback pending peakは全回1、
最大rAF gap 32.8 ms。heap-used samplesは1,776,001–37,043,991 bytesとGCを含めて変動し、
単調増加はなし。session末尾はpending/request map 0、queue null、draining false、Worker alive、
used heap 5,045,796 bytes。ArrayBuffer backing storeは592,704 bytesで、console errorなし。
8-cycle sessionは1つのtabで同じWorkerを維持した反復であり、別ブラウザー起動をまたぐ耐久試験ではない。
CSVは試験後に削除した。

別Juliaプロセスでの再起動を2D/3Dとも検証した。通常中断に加え、子プロセスをchunkの
partial書き込み・flush直後、checkpoint更新前に親から強制終了するケースを追加。
その時点でcheckpointはframe 0/byte offset 0、partialには未確定chunkが残ることを確認し、
別の子プロセスで再開した。余分な末尾と未確定chunkを安全に捨てて再計算し、
ノイズ・waypoint滞留を含む11-frame CSVが一括生成とbyte-for-byte一致した。
`julia tests/test_checkpoint_process_restart.jl`: 28件成功（約61秒）。

Julia APIでは `state`, `frame_start`, `include_header`, `advance_after_last`,
`return_state` を使って同一プロセス内の分割ベイクを連結できる。先行chunkは
`advance_after_last=true, return_state=true` とし、返ったsimを次chunkの `state` に渡す。
後続chunkは `frame_start` を出力開始frameに合わせ、`include_header=false` にする。
最終chunkでは `advance_after_last` を省略する。一括出力との一致には、全chunkで
シミュレーション制御オプションも同一に保つ。物理パラメータとstep/frame境界は検査するが、
制御オプションのfingerprintやディスクcheckpoint、CLI再開はまだ提供しない。
例: `bake(io; frames=10, return_state=true, advance_after_last=true)` の返り値を、
次の `bake(io2; frames=10, frame_start=10, state=sim, include_header=false)` に渡す。

指定可能: `n,frames,fps,substeps,seed,width,height,speed,radius,noise,plane,scale,offset`。
ターゲット追従: `target_x=50 target_y=50 turn_rate=1.5` を追加する。
ターゲットは投影前のsimulation平面座標。周期境界の最短方向を向く。
turn_rateは各stepで群れの整列・ノイズ後に加える補正の上限（rad/秒）で、
総旋回速度の上限ではない。0（既定値）では追従しない。
位置の到達・停止は行わず、一定速度で進むため周回や通過が起こりうる。
領域制御: `region_xmin=25 region_xmax=75 region_ymin=25 region_ymax=75 region_turn_rate=2`
（3Dでは `region_zmin/region_zmax` も必須）。
箱の外では中心へ向けて最大 `region_turn_rate` で旋回し、移動後に箱内へクランプする。
`region_turn_rate=0` でもクランプは有効。frame 0は初期位置のままの場合があり、
保証されるのは各step後の位置。クランプにより境界に粒子が集まることがある。
速度や方向そのものはクランプされない。

渦flow: `flow_x=50 flow_y=50 flow_turn_rate=2 flow_radius=35`。
中心から見た半径方向の周期的な位置から反時計回りの接線方向を求め、
最大 `flow_turn_rate` でその方向へ旋回する。半径内だけで有効。
3DではXY平面内の渦で、z方向成分への直接の接線成分はない。
整列・ノイズ・ターゲット・領域制御と併用でき、順序は整列とノイズの後、
ターゲット、渦、領域の順。flowは硬い拘束ではない。

障害物: `obstacle_x=50 obstacle_y=50 obstacle_radius=15 obstacle_margin=10 obstacle_turn_rate=3`
（3Dでは `obstacle_z` も必須）。
半径+margin以内では外向きへ最大 `obstacle_turn_rate` で旋回し、
移動後に半径内へ入っていたら境界へ押し出す。したがって各step後の粒子は
障害物の内部にない。frame 0は初期位置のままの場合がある。
領域と重なる場合は領域クランプが障害物より後に適用されるため、重なりは避ける。
粒子半径は考慮しない。
複数障害物は `obstacles="50,50,40;25,25,20" obstacle_radii="15;10"`
（2Dは各中心を `x,y`）で指定する。単一指定と同時指定はできない。
押し出しを順に適用するため、重なり合う障害物同士では後の障害物の境界が優先される。

ウェイポイント経路: `waypoints="20,20;50,50;80,30" waypoint_turn_rate=2 waypoint_radius=5 waypoint_loop=true`
（3Dでは各点を `x,y,z` で指定）。各粒子は個別に先頭の点を追い、周期境界の最短距離が
`waypoint_radius` 以下、またはstep中の移動線分が到達半径を通ると次の点へ移る。
`waypoint_loop=false` では最後の点を維持し、
`true` では先頭へ戻る。旋回は各stepで最大 `waypoint_turn_rate*dt`。
ベイク中の各粒子の経路インデックスは独立して進む。制御順はターゲットの後、flow・障害物・
領域の前。ターゲット等と重ねた場合は、後段の制御も方向を補正する。
到達半径は `waypoint_radius` で全点共通にするか、`waypoint_radii="2;5;3"` のように点ごとに指定できる。
区間速度は `waypoint_speeds="3;7;4"` で指定でき、各値はその点へ向かう区間のsimulation単位/秒。
指定がなければ全区間で `speed` を使い、速度は `waypoint_turn_rate>0` のとき正の有限値を点数分指定する。
角と速度の切り替えは、既定では従来どおり即時です。`waypoint_transition_distance=12`
を指定すると、各点の到達半径の外側12 simulation単位から次区間へ向けて方向と速度を補間します。
`waypoint_easing=linear|smoothstep|smootherstep` で補間カーブを選べ、既定は `smoothstep`。
速度は次区間値まで補間し、方向は到達点を取り逃がさないよう曲がりの25%まで先行補間します。
到達後の残りの方向変更は `waypoint_turn_rate` の旋回制限で続けます。
非ループ経路の最終点では次区間がないため補間しません。距離0では補間なしです。
滞留時間は `waypoint_dwells="0.5;0;1"` で点ごとに秒指定できる。0は待機なし。
滞留中は位置を保持し、待機時間はsimulation step単位に切り上げられる。ループ時は同じ点への
再到達で再び待機し、非ループ終点に正の滞留があれば待機後その位置を保持する。
長い経路は `waypoints_file=route.csv` で読み込める。CSVは `x,y` または `x,y,z` の座標ヘッダー必須で、
その後ろへ `radius,speed,dwell` 列をこの順に任意追加できる。1行につき1点。
半径列・速度列・滞留列があれば各点/区間の値として使う。
空行と `#` から始まるコメント行は無視する。`dimension=3` では3Dヘッダーが必須。
ファイル指定とインライン `waypoints` は同時に使えず、CSVの追加列と
`waypoint_radii` / `waypoint_speeds` / `waypoint_dwells` も同じ項目同士は同時に使えない。

speedはsimulation単位/秒、width/height/radiusはsimulation単位。
scaleは出力座標の倍率、offsetは平面に垂直な軸の出力座標。
領域は周期境界なので端で位置が飛ぶ。軌跡を補間する場合は境界を考慮する。
noiseは各simulation stepの角度ノイズで、substeps変更は動きの質にも影響する。
同じ設定・Julia環境なら同じseedで再現できる。既存出力は上書きしない。

## 次の実装
### Blender取り込み（実機検証待ち）

```powershell
blender --background --python-exit-code 1 --python scripts/blender_import_motion_bake.py -- results/motion/demo-seed17.csv results/motion/demo.blend
blender --background --python-exit-code 1 --python tests/blender_motion_bake_check.py
julia tests/test_blender_motion_csv.jl
```

共有メッシュの矢印を粒子IDごとに生成し、位置とクォータニオン回転を各フレームに設定する。
CSV frame 0はBlender frame 1へ対応し、ローカル+ZがCSV方向を向く。
シーンFPSと再生範囲を変更するので、新規シーンへの読み込みを推奨。
整数フレームの位置・方向を再現するベイクであり、サブフレーム補間や周期境界の
移動軌跡を保証しない。既存のblend出力は上書きしない。
大量粒子にはオブジェクト数・キーフレーム数の負荷があるため、まず少数で確認する。

CSV入力検証はBlenderなしで実行可能（既存 `.venv` のPythonをJuliaテストから使用）。
正常入力の方向正規化、11種類の不正入力拒否を検証済み。
実ベイク24フレーム×30 ID、24 FPSの読み込みも確認済み。
Blender実行ファイルはローカル探索で見つからなかったため、シーン生成・回転・保存の
統合テストは未実行。取り込み機能は実験的実装として扱う。

`docs/motion-preview.html` をブラウザで開き、生成したCSVを選択すると再生・停止・フレーム移動・XY/XZ/YZ投影で確認できる。サーバー不要。CSVの時刻で再生し、最終フレームで停止する。

1. DCCへの取り込み例。
2. 領域制御・渦flow・単一/複数障害物・ウェイポイント経路（実装済み）。
3. [x] 3D方向・近傍探索・境界を備える真の3Dモデル（`dimension=3`、3Dターゲット追従含む）。
   次はブラウザ3Dベイクの動き確認済みのため、領域制御とDCC検証を進める。

各段階は再現性・時間整合性のテストに加え、制作上の動きを確認して進める。

## ブラウザ動作検証

2026-12-29: `results/motion/demo-seed17.csv`（24フレーム×30粒子）を
OpenCodeのChromiumでファイル入力から読み込み、以下を確認。

- XY/XZ/YZすべてでCanvasに非透明ピクセルが描画される。
- スライダー入力でframe 10、時刻0.417秒、30 pointsが表示される。
- 制御した時刻で再生進行・停止中のフレーム維持・最終フレーム停止を確認。
- 再生ボタンの実クリックでも実時間の再生が完了し、
  `frame 23 / 23 · 0.958 s · 30 points`、ボタン「再生」に戻る。

これは描画と操作の機能検証であり、視覚表現の品質評価や大規模粒子数の
性能検証ではない。ベイクのJuliaテスト15件も別途成功している。

2026-12-29: `results/motion/target-seed17.csv`
（120フレーム×30粒子、ターゲット50,50、`turn_rate=1.5`）を確認。

- file inputからframe 0/119、0.000秒、30 pointsを読み込む。
- XY/XZ/YZすべてで非透明ピクセルを描画する。
- スライダー入力でframe 60、2.500秒、30 pointsを表示する。
- 再生ボタンの実クリックで進み、最終フレーム119で停止する。
  完了時のstatusは「frame 119 / 119 · 4.958 s · 30 points」
  で、ボタンは「再生」に戻る。
- 周期境界の最短距離で測ったターゲットまでの平均距離は
  初期37.99から最終12.80へ小さくなる。

追従ありの単一ベイクでの確認であり、複数seed・条件の効果検証、
視覚表現の品質評価、Blender取り込みの検証ではない。

2026-12-29: 真の3Dベイク `results/motion/demo3d-seed23.csv`
（48フレーム×30粒子）と3Dターゲットベイク
`results/motion/target3d-seed23.csv`
（120フレーム×30粒子、box 100×100×80、ターゲット50,50,40）を確認。

- file inputからframe 0/119、0.000秒、30 pointsを読み込む。
- XY/XZ/YZすべてで非透明ピクセルを描画する。
- スライダー入力でframe 60、2.500秒、30 pointsを表示する。
- 再生ボタンの実クリックで進み、最終フレーム119で停止する。
- 周期境界の最短距離で測ったターゲットまでの平均距離は
  初期46.69から最終42.65へ小さくなる（この単一条件では接近幅は小さい）。

Juliaの3D幾何テスト（最大旋回角、周期境界、整列）も別途成功。
複数条件の効果検証やBlender取り込みの検証ではない。

2026-12-29: 領域制御3Dベイク `results/motion/region3d-hard-seed23.csv`
（120フレーム×30粒子、領域x/y 25–75、z 10–70）を確認。

- 角度ステアリングのみの版では領域内割合は17.3%（制御なし14.0%）と弱かったため、
  移動後の位置クランプを仕様に含めた。
- CSV検証: frame 0の領域内割合0.200、frame 1以降は1.000、全行では0.993。
- ブラウザ: XY/XZ/YZすべて描画され、最終フレームの領域内割合は1.0。

境界への粒子集中や見た目の滑らかさは未評価。複数条件での比較も未実施。

2026-12-29: 渦flow 3Dベイク `results/motion/flow3d-seed23.csv`
（中心50,50,40、`turn_rate=2`、半径35）を確認。

- ブラウザでXY/XZ/YZすべて描画され、frame 119を表示できる。
- 最終フレームで半径内の11粒子について、方向と反時計回り接線の
  平均ドット積は0.140。初期は−0.002だった。
- この単一条件では渦への整合は弱く、整列・ノイズに勝つ強い渦とは言えない。
  幾何テスト（接線への旋回と半径外無効化）は別途成功している。

2026-12-29: 障害物3Dベイク `results/motion/obstacle3d-seed23.csv`
（中心50,50,40、半径15、margin10）を確認。

- CSV全3600行で中心からの最短距離はframe 0で16.99、frame 1以降16.48以上。
- ブラウザでXY/XZ/YZすべて描画され、実時間再生が最終フレームで停止する。
- 最終フレームの最短距離は25.38。

単一障害物・単一条件の確認であり、見た目の評価ではない。

2026-12-29: 複数障害物3Dベイク `results/motion/obstacles3d-seed23.csv`
（中心50,50,40/半径15と25,25,20/半径10）を確認。

- CSV全行での最短距離はそれぞれ16.48、14.63で、両半径より外。
- ブラウザでXY/XZ/YZすべて描画され、frame 60を表示できる。

重なり合う障害物同士の相互作用や複数条件の比較は未検証。

2026-12-29: ウェイポイント3Dベイク `results/motion/waypoint3d-seed31.csv`
（120 frames×40 points、waypoints 20,20,20 → 50,50,40 → 80,30,60、
loop=true）と対応する2Dベイクを確認。

- JuliaのCSV検査で各ベイク4800行、全値有限、全方向ベクトル単位長を確認。
- ブラウザで3D CSVを読み込み、XY/XZ/YZそれぞれ描画（alpha付き画素数1692/1704/1661）。
- 再生ボタンでframe 119 / 119、4.958秒、40 pointsまで進み停止。
- Juliaテスト99件成功（motion bake 41、3D bake 34、幾何 24）。

単一seedのベイク確認であり、経路追従の見た目や複数seedでの品質評価ではない。

2026-12-29: 大きなstepでウェイポイント半径を飛び越えるケースを2D/3D幾何テストで確認。
通常の到達と周期境界越し（x=98からx=2へ向かう）移動のどちらも、
線分が半径を通過したstepで次のpoint indexへ進む。motion-bakeテスト103件成功。

2026-12-29: waypoint CSVのCLI取込を2D/3Dでテスト。ヘッダー付きルートで
ベイクが作られ、2Dでは同じseedの制御なし出力と異なること、コメント/空行の無視、
不正な列数の拒否と一時ファイルの後始末を確認。CLIテスト7件成功。

2026-12-29: waypointごとの到達半径をAPI/CLIとCSV radius列で確認。
2D/3Dの直接制御、route CSVの radius列、インライン `waypoint_radii` 指定が通り、
半径数の不一致・非正値・CSV列の競合を拒否。motion-bakeテスト109件、CLIテスト11件成功。

2026-12-29: waypoint速度プロファイルを2D/3Dの直接stepで確認。profile `[3,7]` の
区間移動量が `dt=0.1` でそれぞれ0.3/0.7になり、既定速度2.0を上書きする。
インライン指定と2D複合radius/speed列、3D speed列からのベイクも成功。
motion-bakeテスト119件、CLIテスト14件成功。

2026-12-29: waypoint dwellを2D/3Dで確認。到達時のstep単位カウントダウン、
高速stepが半径を横切る場合の到達位置スナップ、ループ再到達時の再待機、
非ループ終点での停止保持を検証。CSVの `dwell` 列と不正値拒否も確認。
motion-bakeテスト146件、CLIテスト18件成功。

2026-12-29: waypoint transition easingを2D/3Dで検証。到達半径の外側で
次区間の方向と速度へ補間し、linear/smoothstep/smootherstepの検証と
既定無効時の既存挙動を確認。2DインラインCLIと3D route CSV CLIでも成功。
motion-bakeテスト162件、CLIテスト18件成功。

同日、長尺のmulti-seed検証を追加。1200 frames×24粒子、30 FPS・2 substeps、
2D/3D各3 seed（7,19,41）で4点ループ経路を比較した。方向ブレンドを全量先行させる試行は
到達数がbaseline 162–229回から3–8回へ落ちたため、先行方向ブレンドを曲がりの25%に抑えた。
再検証では到達数は2D 222–229→185–212、3D 162–168→151–172。
step単位の最大速度ジャンプは全6条件で10.0→0.151、速度範囲は6–16を維持。
長尺テスト57,646件成功し、2D/3D各28,800行のベイクCSVで全数値有限・方向単位長を確認。
再現コマンドは `julia tests/test_waypoint_easing_long.jl`。

同日、検証尺を3600 frames（30 FPSで120秒）へ延長し、seed 73/101/203を追加して
2D/3D各6 seedで再実行。到達数は2D baseline 716–725回に対しeasing 659–734回、
3D baseline 558–567回に対しeasing 540–599回。全12比較で速度範囲6–16、
最大step速度ジャンプ10.0→0.151を維持した。
長尺テスト172,888件成功。各3D/2DベイクCSVは86,400行で、数値有限・方向単位長を確認。

同日、さらに10800 frames（30 FPSで360秒）へ延長し、seed 307/509/887を追加して
2D/3D各9 seedで再実行。到達数は2D baseline 2214–2230回に対しeasing 2159–2403回、
3D baseline 1752–1770回に対しeasing 1758–1863回。
全18比較で速度範囲6–16、最大step速度ジャンプ10.0→0.151を維持した。
長尺テスト518,530件成功。各2D/3DベイクCSVは259,200行で全数値有限・方向単位長を確認。

同日、検証尺を30分（54000 frames）へ延長し、seed 997を追加して2D/3D各10 seedで比較。
到達数は2D baseline 11224–11239回に対しeasing 11146–12219回、
3D baseline 8882–8888回に対しeasing 9024–9447回。
全20比較で速度範囲6–16、最大step速度ジャンプ10.0→0.151。
テスト2,592,144件成功し、各2D/3D CSV（1,296,000行）で全数値有限・方向単位長を確認。
PowerShell実行: `$env:SWARM_EASING_MINUTES='30'; julia tests/test_waypoint_easing_long.jl`

同日、検証尺を60分（108000 frames）へ延長し、seed 1601を追加して2D/3D各11 seedで比較。
到達数は2D baseline 22489–22503回に対しeasing 22388–24488回、
3D baseline 17798–17809回に対しeasing 18131–18931回。
全22比較で速度範囲6–16、最大step速度ジャンプ10.0→0.151。
テスト5,184,158件成功（実行時間16分10秒）。各2D/3D CSV（2,592,000行）で全数値有限・方向単位長を確認。
PowerShell実行: `$env:SWARM_EASING_MINUTES='60'; julia tests/test_waypoint_easing_long.jl`

同日、検証尺を120分（216000 frames）へ延長し、seed 2711を追加して2D/3D各12 seedで比較。
到達数は2D baseline 45000–45029回に対しeasing 44865–49038回、
3D baseline 35630–35651回に対しeasing 37061–37898回。
全24比較で速度範囲6–16、最大step速度ジャンプ10.0→0.151。
テスト10,368,172件成功（実行時間35分56秒）。各2D/3D CSV（5,184,000行）で全数値有限・方向単位長を確認。
PowerShell実行: `$env:SWARM_EASING_MINUTES='120'; julia tests/test_waypoint_easing_long.jl`

同日、検証尺を240分（432000 frames）へ延長し、seed 3203を追加して2D/3D各13 seedで比較。
到達数は2D baseline 90053–90075回に対しeasing 89829–98125回、
3D baseline 71292–71310回に対しeasing 74988–75818回。
全26比較で速度範囲6–16、最大step速度ジャンプ10.0→0.151。
テスト20,736,186件成功（実行時間90分03秒）。各2D/3D CSV（10,368,000行）で全数値有限・方向単位長を確認。
PowerShell実行: `$env:SWARM_EASING_MINUTES='240'; julia tests/test_waypoint_easing_long.jl`
