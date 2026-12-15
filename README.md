# 三角形による画像近似

半透明（不透明度0.5）の三角形を重ね、遺伝的アルゴリズム（GA）で目標画像を近似します。
現在の目的関数は RMSE・MSE・MAE です。
追加の任意依存を導入すると、学習済みLPIPS v0.1も目的関数として使えます。
`hybrid` では、RMSE/255とLPIPSの重み付き和も最小化できます。

## 実行

Python 3.14 以上と `uv` を使用します。

```powershell
uv sync
uv run sample --img img/pearl_earring.jpg --loss mae --seed 0 --name PearlMAE
```

標準条件は100世代、各三角形の候補50個、エリート10個、三角形100枚、画像100×100画素です。
交叉・突然変異は修正版（`--operators improved`、既定）です。
授業配布版のままの演算子は `--operators legacy` で使えます（[交叉・突然変異の修正](#交叉突然変異の修正)）。
図形は `--shape-mode` で三角形（既定）・長方形・混在から選べます（[図形の種類](#図形の種類三角形長方形混在)）。
`--use-prev` で同じ名前の直近結果を初期解として再探索できます。
これは乱数状態・集団全体を復元する厳密な中断再開ではありません。
新規実行では `TotalGen` を0から数えます。

## 交叉・突然変異の修正

授業配布の `triangleGA2.ipynb` から引き継いだ演算子には、次の2つの問題がありました。

- **交叉**：親を適応度順ではなく、並べ替え前の配列の先頭付近（集団50なら0〜12番）から選んでいた。
  エリートは配列の末尾に追加されるため、親になることがなかった。
- **突然変異**：0〜1の乱数を足して1の剰余をとるため、一様乱数による引き直しと同じだった。
  頂点や色を少しだけずらす微調整ができなかった。

そのため、エリートの保存を除けば、探索は毎世代のランダム生成とほぼ同じでした。
修正版（`src/sample.py` の `breed`）は、三角形の層ごとに次の手順で子を作ります。

1. その層の上位 `EliteCount` 個体から親を2つ選ぶ。
2. 各次元を確率0.3で2番目の親から受け継ぐ（一様交叉）。
3. 各次元に確率0.4で正規分布の摂動を加え、0〜1に収める。標準偏差は0.16から最終世代の0.01まで線形に小さくする。
4. 子の1割はランダムに作り直し、多様性を保つ。

設定値は `triangleGA` のクラス属性（`CrossoverRate` など）です。
`--use-prev` では前回の解を1個体そのまま残し、ほかの複製に同じ摂動を加えます。
三角形を1枚ずつ順に選ぶ評価と、エリートの保存は変えていません。

同じ予算（100世代、集団50、エリート10、三角形100枚、RMSE、シード0・1・2）で比較した探索中最良のRMSEです。

| 画像（画素数） | 授業配布版 | 毎世代ランダム生成 | 修正版 |
| --- | ---: | ---: | ---: |
| 真珠の少女（100×100） | 27.27 ± 0.42 | 27.31 ± 0.17 | 19.00 ± 0.18 |
| 安田講堂（150×100） | 33.80 ± 0.40 | 33.31 ± 0.47 | 24.41 ± 0.22 |
| 最後の晩餐（160×80） | 26.70 ± 0.28 | 26.47 ± 0.23 | 19.45 ± 0.37 |

平均 ± 標本標準偏差です。安田講堂と最後の晩餐は、授業資料PDFに埋め込まれた低解像度の画像を使いました。
この安田講堂は `img/yasuda_auditorium.jpg` とは別の写真で、リポジトリには含めていません。
真珠の少女は `experiment.py --operators legacy/improved` でも同じ値を確認しました。
授業資料の設定（集団1000、エリート100）では比較していません。

この修正より前の実験結果（RMSE・MAE・LPIPS・混合目的関数）はすべて授業配布版の演算子によるものです。
修正版と比べる場合は、`--operators legacy` で再実行して条件を揃えてください。

## 参照画像

| 画像 | 元画像 | グレースケール版 |
| --- | --- | --- |
| 真珠の耳飾りの少女 | `img/pearl_earring.jpg`（1280×1516画素） | `img/pearl_earring_grayscale.png` |
| ムンクの叫び | `img/scream.jpg`（1280×1589画素） | `img/scream_grayscale.png` |
| 東京大学安田講堂 | `img/yasuda_auditorium.jpg`（360×240画素） | `img/yasuda_auditorium_grayscale.png` |

安田講堂は直線の多い建築物で、授業資料でも三角形近似がうまくいかない例として挙げられています。
横長（3:2）なので、実行時は `--width 150 --height 100` などで縦横比を保つことを勧めます。
`experiment.py` と `lpips_sweep.py` は全画像に同じ幅・高さを使うため、縦横比の違う画像は別々に実行してください。

### 追加の参照画像

画像の性質（なめらかな色の変化・規則的な模様・2値・直線の多い建築物など）によって近似のしやすさや LPIPS の効果が変わるかを調べるための画像です。

| 画像 | ファイル（画素数） |
| --- | --- |
| 黒猫のシルエット（2値） | `img/cat_binary.jpg`（306×360） |
| 積乱雲 | `img/cumulonimbus.jpg`（638×480） |
| グラデーション | `img/gradation.jpg`（632×316） |
| モナ・リザ | `img/mona_lisa.jpg`（365×547） |
| 睡蓮の絵画 | `img/mone.jpg`（516×387） |
| 水玉模様 | `img/polca_dots.jpg`（554×554） |
| 高層ビル | `img/structure.jpg`（452×678） |
| 凱旋門 | `img/triumphal_arch.jpg`（547×365） |
| 風車 | `img/windmill.jpg`（387×516） |

縦横比が 1:1 でない画像は、`--width`・`--height` で縦横比を保って実行してください（例：グラデーションは `--width 141 --height 71`）。

### グレースケール版

元画像と同じ解像度の8ビット・グレースケールPNGを用意しています。

OpenCVの `COLOR_BGR2GRAY` で変換し、PNGとして可逆圧縮しています。
実験では画像読み込み時にRGBの3チャンネルに展開されるため、そのままLPIPSの入力として使えます。
Colabノートブックにも内蔵しています。設定セルの `IMAGES` を次のように変更してください。

```python
IMAGES = ["img/pearl_earring_grayscale.png", "img/scream_grayscale.png"]
```

元画像から再生成する場合は、次を実行してからColabノートブックを再生成します。
引数なしでは少女と叫びを変換します。画像を指定すると、その画像だけを変換します。

```powershell
.\.venv\Scripts\python.exe scripts/create_grayscale_images.py
.\.venv\Scripts\python.exe scripts/create_grayscale_images.py img/yasuda_auditorium.jpg
.\.venv\Scripts\python.exe scripts/build_colab_notebook.py
```

## 目的関数と乱数シードの比較

```powershell
uv run experiment
```

既存の仮想環境を使い、パッケージを再インストールせず直接実行する場合：

```powershell
.\.venv\Scripts\python.exe src/experiment.py
```

同梱2画像 × 3目的関数 × 3シード（0・1・2）の18実験を3プロセスで実行します。
各実験は前回結果を使わず、PythonとNumPyの乱数シードを設定して開始します。
同一シードの初期集団と探索予算を揃えて比較します。演算子は `--operators` で選べます（既定は修正版）。

```powershell
uv run experiment --images img/pearl_earring.jpg --seeds 0 1 2 3 4 --workers 3 --output Out/experiments/pearl_5seeds
```

`-g/--generations`、`-p/--population`、`-e/--elite-count`、`-s/--shapes`、
`--width`、`--height`、`--losses` で条件を変更できます。
`--output` を省略すると `Out/experiments/<実行日時>/` を作成します。
既存ディレクトリへの上書きは拒否します。`Out/` はGit管理対象外です。

出力ファイル：

- `manifest.json`：条件、画像とソースのSHA-256、ライブラリのバージョン、実行状態。
- `source/`：実行時のソースのコピー。
- `report_source/`：集計を再生成した場合のソースのコピー（元の実行時ソースは保持）。
- `summary.csv`：各実験の探索中最良解と最終世代、それぞれのRMSE・MSE・MAE。
- `aggregate.csv`：画像・目的関数ごとの平均、標本標準偏差、最小・最大。
- `comparison_<画像>_best.png` / `comparison_<画像>_final.png`：目的関数×シードの比較画像。
- `convergence_<画像>.png`：探索中最良値（実線）と各世代の値（薄線）。縦軸は各目的関数の単位。
- `rmse_mse_checks.json`：同一シードのMSE／RMSEについて、全世代の遺伝子一致と数値関係を検証。
- `progress.json`：完了した実験と失敗の情報。失敗時は各実験の `run.log` を確認。
- `runs/<画像>/<目的関数>/seed_<値>/`：最良解・最終解の画像と遺伝子、世代履歴、実行ログ。
- `raw/`：GAが出力する全世代のJSON・定期画像・図形ごとの誤差。

GAを再実行せず、完了済みの実験から集計と図だけを再生成できます。

```powershell
.\.venv\Scripts\python.exe src/experiment.py --report-only Out/experiments/baseline_20261204
```

### 結果の読み方

ここでの「最良解」は指定した探索予算内で見つかった最小値であり、大域的最適解を保証しません。
このGAでは前世代より悪化することがあるため、最終世代と探索中最良解を区別します。
各層の上位個体を組み合わせて次世代を作るので、エリートを保存していても全体の誤差は増えることがあります。
MSEとRMSEは単調変換の関係なので候補の順位が同じです。通常は同一シードで同じ解になります。
独立した2種類の評価基準としては数えず、MAEとの差とシード間のばらつきを確認してください。
生のMSEとRMSEの数値を直接比較せず、`summary.csv` の共通指標を使います。

まだ人間による評価は収集していません。数値の小ささと人間の知覚的な類似度・美的好みが
一致するかは、この実験だけでは判断できません。比較画像はその後の人手評価の材料になります。

## 図形の種類（三角形・長方形・混在）

`sample.py`・`experiment.py`・`lpips_sweep.py` の `--shape-mode` で、重ねる図形を選べます。

| モード | 図形 | 遺伝子 |
| --- | --- | --- |
| `triangle`（既定） | 三角形 | 9次元（従来どおり。結果も変更前と同じ） |
| `rectangle` | 軸に平行な長方形 | 9次元。形の6次元のうち先頭4次元（中心x・y、半幅、半高さ）を使い、残り2次元は使わない |
| `mixed` | 1枚ごとに三角形か長方形 | 10次元。末尾の1次元が0.5未満なら三角形、0.5以上なら長方形 |

`mixed` では、形を選ぶ遺伝子も交叉・突然変異の対象になり、GAがどちらの形を使うかを選びます。
長方形は面積の上限も形のパラメータ数も三角形と違いますが、枚数はどちらも1枚と数えます。

```powershell
.\.venv\Scripts\python.exe src/experiment.py --images img/yasuda_auditorium.jpg --losses rmse --width 150 --height 100 --shape-mode mixed --output Out/experiments/yasuda_mixed
```

使ったモードは各世代のJSON（`shape_mode`）、`summary.csv`、manifestに記録します。
`summary.csv` の `best_rectangle_share` / `final_rectangle_share` は、解に含まれる長方形の割合です。
`--use-prev` は、前回と同じモードのときだけ使えます。`shape_curve.py` は各実験のモードで描き直し、モードと枚数ごとに曲線を分けます。

安田講堂（150×100、RMSE、100枚、30世代、シード0）で試した結果です。動作確認のための短い探索で、比較実験ではありません。

| モード | RMSE | MAE | 長方形の割合 |
| --- | ---: | ---: | ---: |
| `triangle` | 22.17 | 13.78 | 0.00 |
| `rectangle` | 20.70 | 12.98 | 1.00 |
| `mixed` | 21.30 | 13.68 | 0.20 |

## 三角形の枚数と誤差の曲線

このGAは三角形を1枚ずつ順に選び、各層はそれより前の層だけを見て評価されます。
そのため、N枚の解の先頭n枚は、それ自体がn枚の近似になっています。
`src/shape_curve.py` は完了済みの実験の最良解を1枚ずつ描き直し、n＝0〜N枚それぞれのRMSE・MAEを記録します。
N枚の実験1本から、枚数ごとの誤差の曲線 L(n) が得られます。

```powershell
.\.venv\Scripts\python.exe src/shape_curve.py Out/experiments/improved_pearl_scream Out/experiments/improved_s200_pearl_scream --output Out/analysis/shape_curve_pearl_scream
```

`experiment.py` の出力ディレクトリを複数指定できます。画像サイズや三角形数が違う実験も一度に渡せます。
RMSEかMAEで最適化した実験だけを扱います。

出力ファイル：

- `curves.csv`：実験・画像・目的関数・シード・三角形数（予算）ごとの、n枚目までを描いた時点のRMSE・MAE（n＝0は灰色のキャンバス）。
- `curve_<画像>.png`：上段がシード平均のL(n)（帯は最小〜最大）、下段が1枚あたりの誤差の減り幅（10枚の移動平均、対数軸）。
- `penalized_counts.csv`：ペナルティcごとに L(n) + c·n を最小にする枚数 `n_star`。`reached_budget` がTrueなら、まだ枚数を増やす余地があります。
- `strip_<画像>_<目的関数>_<三角形数>_seed<シード>.png`：n＝10, 25, 50, 100, 150, 200 枚の画像の並び（`images/` に各画像）。

ペナルティcは「1枚追加して誤差がc以上下がるなら追加する」という基準と同じです（既定は0.1・0.05・0.02・0.01）。
単位は各目的関数の値（RMSEなら8ビットの画素値）です。`--penalties` で変更できます。
長い実験の先頭n枚と、予算n枚の実験は、交叉・突然変異の確率スケジュールや乱数の消費順が違うため、完全には一致しません。

## 検証

```powershell
uv run python -m unittest discover -s tests -v
```

同一シードの再現性、MSE／RMSEの解の一致、異なるシードの多様性、修正版演算子の親の選び方・摂動の大きさ・範囲、保存遺伝子からの
再描画と指標の整合性、最良解の抽出、集計・図の生成、新規実行と再開の世代数を検証します。

実装とCLIの入口は `src/sample.py` と `src/experiment.py` です。
`src/sample.ipynb` とルートの `main.py` は今回の実験には使用しません。

## LPIPSの推論速度とGPU

学習済みAlexNet版LPIPS v0.1を固定し、参照画像との知覚的な近さを評価します。
美的な好ましさは評価しません。学習・逆伝播は行わず、`eval()` と `inference_mode()` を使います。
参照画像の特徴をキャッシュし、同じ三角形の候補をまとめて推論します。
入力は100×100画素のRGBを[-1,1]へ変換し、224×224などへのリサイズは行いません。
LPIPSでの実験では、このプロジェクトのCLIは幅・高さ64以上を要求します。

候補評価数は標準条件で **100世代 × 100三角形 × 50候補 = 50万件／実験** です。
各三角形の候補50件はまとめられますが、次の三角形は前の選択結果に依存するので順次評価します。
CPUでも実行できます。GPUの要否は、候補50件の実測時間と必要な実験数から判断してください。

### ローカルCPUの導入と計測

PyTorchのCPU/CUDAビルドは実行環境に合わせて選びます。
この作業環境ではCPU版を次のコマンドで導入しました。

```powershell
uv --cache-dir Out/uv-cache pip install --python .venv/Scripts/python.exe torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv --cache-dir Out/uv-cache pip install --python .venv/Scripts/python.exe lpips
.\.venv\Scripts\python.exe src/benchmark_lpips.py --device cpu --repeats 20 --warmup 3
```

プロジェクトの任意依存としては `uv sync --extra perceptual` でも導入できます。
CUDAを使うにはCUDA対応PyTorchが必要です。CPU版で `torch.cuda.is_available()` がFalseでも、
PCにGPUが存在しないことは意味しません。
対応ビルドの選択は [PyTorch公式](https://pytorch.org/get-started/locally/) を参照してください。

初回はImageNetのAlexNet重み（約233MiB）を `Out/model-cache/` に取得します。
ベンチマークは初回取得・読み込み・参照特徴の準備を定常推論から除外し、ウォームアップ後の中央値・最小・最大をJSONに保存します。
GPUでは計時前後に同期し、割り当てメモリのピークも記録します。
バッチサイズ1・10・50それぞれで、推論だけと三角形描画を含む時間を測ります。
100世代換算には交叉・突然変異・最良画像の再評価・ログ・ファイル出力などを含めないため、完走時間そのものではありません。

2026-12-04のローカルCPU実測（AlexNet、float32、4スレッド、100×100）：

| 推論バッチ | 50候補の評価中央値（20回） | 描画込み100世代換算 |
| --- | ---: | ---: |
| 1 | 約394ms | 約74分 |
| 10 | 約147ms | 約27分 |
| 50 | 約122ms | 約23分 |

別の5回計測ではバッチ50で約76ms、描画込み約14分換算でした。
負荷や実行時の状態による変動があるため、利用する環境で再計測してください。
記録は `Out/benchmarks/lpips_cpu_alex_20261204*.json` にあります。GPU速度は未測定です。
実際のGAでも、少女・シード0・10世代・三角形100枚・集団50・エリート5・CPUで試走しました。
ワーカー内のモデル初期化と探索等を含めて約147秒で、100世代への単純換算は約25分です。
100世代は未完走です。結果は `Out/experiments/lpips_cpu_pilot_20261204/` に保存しています。

### GAでの実行

10世代の動作・時間確認（探索予算が違うので100世代の既存結果との優劣比較には使いません）：

```powershell
.\.venv\Scripts\python.exe src/sample.py --loss lpips --device cpu --seed 0 --name LPIPSTrial -g 10 -e 5
```

同じ探索予算でRMSE・MAE・LPIPSを比較する場合：

```powershell
.\.venv\Scripts\python.exe src/experiment.py --losses rmse mae lpips --seeds 0 1 2 --device auto --workers 1
```

LPIPSを含む実験は全目的関数の最良解・最終解に同じLPIPSのスコアも付けます。
LPIPS選択時の標準ワーカー数は1で、モデルの重複とGPU競合を避けます。
`--lpips-net alex`、`--lpips-batch-size 50`、`--torch-threads 4` が標準です。
モデル・バージョン・実行デバイス・バッチサイズは結果に保存します。
CPU/GPU間でのビット単位の一致は保証せず、比較実験では設定を揃えてください。
公式forwardとキャッシュ実装の一致、バッチ分割、参照画像変更、GAの保存・再評価をテストします。

### Colab

`notebooks/lpips_colab.ipynb` をColabにアップロードすると、ソースと同梱画像を展開できます。
GPUランタイムを選び、上から実行してください。Colabの既存PyTorchを使い、プロジェクト全体のPython要件で環境を作り直す必要はありません。

1. CPU／利用可能ならGPUのベンチマークを実行。
2. 必要なら `RUN_PILOT = True` で10世代の試走。
3. 計測結果を見て `RUN_FULL = True` で2画像×3目的関数×3シードの18条件を実行。
4. 結果をZIPでダウンロード。

GPUの機種や利用時間は保証されません（[Colab FAQ](https://research.google.com/colaboratory/faq.html)）。
Colabランタイムの消去に備え、必要な結果を保存してください。
ノートブック内蔵のソースを更新するには次を実行します。

```powershell
.\.venv\Scripts\python.exe scripts/build_colab_notebook.py
```

LPIPSで良い数値を得ることと、人間が近いと感じることは別途検証します。
同じ予算で生成した結果について、指標名を伏せた参照画像とA/Bの比較評価を次の段階で収集します。
手法の仕様は [LPIPS原論文・公式実装](https://github.com/richzhang/PerceptualSimilarity) を参照してください。

## Colabで世代数・三角形数をまとめて比較する

`notebooks/lpips_sweep_colab.ipynb` をColabにアップロードし、GPUランタイムで上から実行します。
目的関数はLPIPSに固定した専用ノートブックです。既存の速度計測ノートブックとは別ファイルです。
設定セルで次のリストを変更できます。

```python
GENERATION_COUNTS = [100, 200]
TRIANGLE_COUNTS = [50, 100]
SEEDS = [0, 1, 2]
IMAGES = ["img/pearl_earring.jpg", "img/scream.jpg"]
```

既定は24条件です。集団50、エリート10、100×100画素、LPIPS-AlexNet v0.1、バッチ50、1ワーカーを固定します。
すべての世代予算はエリート数より大きくしてください。
各条件は新規の独立した探索で、前の条件の解を引き継ぎません。
世代予算は交叉・突然変異の確率にも使うため、200世代の先頭100世代が100世代の実験と一致するとは限りません。

ユーザー提供のTesla T4実測では、バッチ50で候補50個のLPIPS評価が約7.58ms、描画込みで約17.43msでした。
同じ解像度・集団数・モデル・バッチ設定での参考時間は次のとおりです（保存やGAの管理処理などは別途）。

| 世代数 | 三角形数 | 1画像・1シード | 2画像・3シードの合計 |
| --- | ---: | ---: | ---: |
| 100 | 50 | 約1.45分 | 約8.7分 |
| 100 | 100 | 約2.90分 | 約17.4分 |
| 200 | 50 | 約2.90分 | 約17.4分 |
| 200 | 100 | 約5.81分 | 約34.9分 |

合計は約78分です。ノートブックは既定では再ベンチマークを省略し、`REMEASURE=True` で再計測できます。
画像サイズ・集団数・モデル・バッチを変更した場合、再計測なしでは既存値からの時間推定を省略します。
実行前に条件数と参考時間を表示します。計算中は30秒ごとに進行中の世代を表示します。

CLIでも実行できます。

```powershell
.\.venv\Scripts\python.exe src/lpips_sweep.py --generations 100 200 --shapes 50 100 --seeds 0 1 2 --device cuda --population-ms 17.428717 --plan-only
.\.venv\Scripts\python.exe src/lpips_sweep.py --generations 100 200 --shapes 50 100 --seeds 0 1 2 --device cuda --output Out/lpips_sweeps/t4_trial
```

`Out/lpips_sweeps/<日時>/` 以下に保存します。

- `plan.csv` / `manifest.json`：全条件、入力・ソースのハッシュ、ライブラリ、実行状態。
- `progress.json`：完了済み・失敗した実験。各実験の完了時に更新。
- `summary.csv`：各解の世代予算・三角形数・シード・最良／最終LPIPS・RMSE・MAE・所要時間。
- `aggregate.csv`：画像・世代予算・三角形数ごとのシード平均・標準偏差・最小・最大。途中結果には完了数 `n` と予定シード数を明記。
- `lpips_grid_<画像>.png`：世代数×三角形数ごとの平均最良LPIPS。全シードが完了した条件だけ表示。
- `figures/g_<世代>_shapes_<三角形>/`：参照画像とシード別の最良／最終画像、収束曲線。
- `runs/` / `raw/`：各実験の遺伝子・画像・ログ。実行したGPUの名前もLPIPSメタデータに記録。
- `source/`：実行時のソース。

### 中断後の再実行

同じ条件で `--resume --output <元の出力先>` を指定すると、完了済みの実験を再利用します。
中断した実験は同じシードで最初からやり直し、`attempt_2/` 以降に保存して元の途中結果を残します。
世代途中の集団・乱数状態を復元する機能ではありません。
条件・画像・ソース・ライブラリのバージョンが変わった場合は、新しい出力先を使ってください。

Colabでは設定セルの `RESUME_OUTPUT` に元の出力先を指定します。
ランタイムが削除されても再実行したい場合は、Driveをマウントして `OUTPUT_ROOT` をDrive内へ変更しておきます。
`OUTPUT_ROOT` の既定はランタイム内のローカルフォルダです。最後のセルで結果をZIPダウンロードできます。

## RMSE/255とLPIPSを混合し、λを比較する

目的関数 `hybrid` は次を最小化します。

```text
L = (1 - lambda) * (RMSE / 255) + lambda * LPIPS
```

8ビットRGBのRMSEを255で割って0〜1に正規化します。LPIPS自体が0〜1に収まる保証や、
λ=0.5で両項の影響が同じになる保証はありません。λは0〜1の有限値で指定します。

- λ=0：RMSE/255のみ。探索中のLPIPS推論を省略します。RMSEと候補の順位が同じになります。
- λ=1：LPIPS単独と同じです。
- 0<λ<1：正規化RMSEとLPIPSの重み付き和です。

参照特徴のキャッシュ、LPIPSのバッチ推論、固定した学習済みモデルを使います。
今回の比較では、三角形を順に選ぶ探索手順・演算子・RGBによる色の表現を揃えます。

### Colabで実行

`notebooks/hybrid_sweep_colab.ipynb` をアップロードしてGPUランタイムで上から実行します。
ソース・カラー画像・グレースケール画像を内蔵し、設定セルで条件を変えられます。

```python
LAMBDAS = [0.0, 0.25, 0.5, 1.0]
GENERATION_COUNTS = [100]
TRIANGLE_COUNTS = [100]
SEEDS = [0, 1, 2]
IMAGES = ["img/pearl_earring_grayscale.png"]
```

既定は12実験です。各λで同じシードから新規に開始し、λの値を保存先・メタデータ・CSVに記録します。
λ=0の探索ではLPIPSを使いませんが、比較用の最良解・最終解には共通のLPIPSスコアも付けます。
参考時間はLPIPS単独の計測値を全λに適用した概算で、混合RMSE項や保存などのコストを含みません。

### CLIで実行

単一のλ：

```powershell
.\.venv\Scripts\python.exe src/sample.py --loss hybrid --mix-lambda 0.25 --device cpu --seed 0 --name Hybrid025
```

複数λと世代数・三角形数の直積（`--lambdas` を省略すると従来のLPIPS単独実験）：

```powershell
.\.venv\Scripts\python.exe src/lpips_sweep.py --lambdas 0 0.25 0.5 1 --generations 100 --shapes 100 --seeds 0 1 2 --images img/pearl_earring_grayscale.png --device cuda --plan-only
.\.venv\Scripts\python.exe src/lpips_sweep.py --lambdas 0 0.25 0.5 1 --generations 100 --shapes 100 --seeds 0 1 2 --images img/pearl_earring_grayscale.png --device cuda
```

`experiment.py --losses hybrid --mix-lambda 0.25` でも単一λの一括実験ができます。
混合関数だけを使う場合のλ=0はLPIPS依存を必要としません。一括比較ではLPIPSの採点にも使うため、任意依存 `perceptual` が必要です。

### 保存と結果の読み方

既定の保存先は `Out/hybrid_sweeps/<日時>/` です。

- `runs/`・`raw/` は `lambda_0.0/` などのパスでλを分離。
- `summary.csv`：λ、各λ自身の目的関数が最小の世代、最良／最終の混合値・RMSE・RMSE/255・LPIPS・MAE。
- `aggregate.csv`：画像×世代数×三角形数×λごとのシード集計。
- `figures/g_<世代>_shapes_<三角形>/comparison_<画像>_best.png`：λを行、シードを列にした比較画像。最終解も別ファイルに保存。
- 同じフォルダの `convergence_<画像>.png`：λごとにパネルを分けた混合目的関数の収束曲線。
- `lambda_tradeoff_<画像>.png`：同じ最良画像のRMSE/255とLPIPS。薄い点が各シード、誤差棒がシード平均±標本標準偏差。

**異なるλの混合値Lを直接比べて最良λを選ばないでください。**
λが違えば目的関数自体が違います。画像と共通のRMSE/255・LPIPSでトレードオフを確認します。
「best」は各λの目的関数が最小だった画像であり、各成分の独立した最小値ではありません。

中断後は、同じλリスト・条件・ソース・ライブラリのまま `--resume --output <元の保存先>` で完了済み実験を再利用できます。
設定を変える場合は新しい保存先にしてください。Colabでは `RESUME_OUTPUT` で指定します。

検証では混合式・不正λの拒否に加え、同一シードでλ=0とRMSE、λ=1とLPIPSの全体の解が一致すること、
λごとの集計・保存・完了結果の再利用、およびColab内蔵ソースの一致を確認します。

## 対話型進化（IEC）：好みの作風を選ぶ

LPIPSは「人が似ていると判断するか」を測る距離で、人が美しいと感じるかは測りません。
そこで、人が作品を選び、その選択でGAを進める対話型進化（IEC）を用意しました。

三角形の遺伝子（100枚×9次元）を人が直接選ぶのは負担が大きすぎます。
そこで、三角形の配置はこれまでの実験の解（もとになる解）をそのまま使い、人は次の作風の遺伝子だけを進化させます。

| 遺伝子 | 範囲 | GAでの値 | 見た目への効き方 |
| --- | --- | --- | --- |
| もとになる解 | 少女・叫びで各18個 | — | λ = 0・0.03・0.05・0.1 の解と、長方形・混在の解（それぞれ3シード） |
| `shape_fraction` | 0.5〜1 | 1 | 先頭の何割の図形を描くか（抽象度） |
| `alpha` | 0.35〜0.75 | 0.5 | 図形の不透明度 |
| `saturation` | 0.5〜1.5 | 1 | 彩度 |
| `contrast` | 0.8〜1.2 | 1 | コントラスト（128を中心） |
| `shrink` | 0.85〜1 | 1 | 図形を中心に向かって縮める（隙間ができる） |
| `background` | 64〜192 | 128 | 背景の灰色の明るさ |

λ ≥ 0.25 の解は絵が崩れすぎているため、候補に入れていません。

作風の範囲は、絵が原型を保つように狭めています。
はじめは範囲を広く（`shape_fraction` 0.1〜1、`alpha` 0.2〜0.9、`saturation` 0〜2、`contrast` 0.5〜1.5、`shrink` 0.4〜1、`background` 0〜255）とり、新しい個体を全範囲から一様に選んでいました。
しかし、目標画像とのRMSEがもとの解の中央値2.4〜2.7倍になり、9割以上が1.5倍を超えたため、好みではなく「まだ原型の分かる絵」を選ぶ作業になっていました。
いまは上の範囲に狭め、最初の世代と各世代のランダムな個体も、GAでの値を中心に標準偏差0.25（範囲を0〜1に直した値で）の正規分布から選びます。
この場合のRMSEは中央値でもとの解の約1.16倍、1.5倍を超えるのは3〜6%です。
GAでの値の組み合わせで描くと、GAの出力と画素単位で一致します（テストで確認）。
描き直すだけで探索は要らないため、9枚の絵がすぐに表示されます。

1世代では9枚を見せ、参加者が気に入ったものを1〜3枚選びます。
次の世代は、選ばれた個体（そのまま残す）、ランダムな個体1つ（GAでの値の近くから選ぶ）、選ばれた個体どうしの子で作ります。
子は一様交叉と突然変異で作ります。突然変異は確率0.5、標準偏差は0.15から0.05へ減らし、もとになる解は確率0.15で入れ替えます。
表示する位置は毎世代並べ替えます。絵は2枚で、それぞれ10世代選びます。順番は参加者ごとにランダムです。

### 参加者に試してもらう

[`notebooks/iec_colab.ipynb`](notebooks/iec_colab.ipynb) を参加者に渡します。
Colabで「すべてのセルを実行」すると画面が出て、名前を入れて始められます。GPUも追加のインストールも要りません。
終わると記録（JSON）がダウンロードされるので、送ってもらいます。

手元のJupyterで試す場合は ipywidgets を入れてください。

```powershell
uv pip install ipywidgets
```

```python
import sys; sys.path.insert(0, "src")
import iec, iec_ui
app = iec_ui.IECApp(iec.load_bases("data/iec_bases.json"), ["pearl_earring", "scream"])
app.show()
```

もとになる解は `data/iec_bases.json` にまとめてあります。実験が増えたら、次のコマンドで作り直し、ノートブックも作り直してください（`scripts/build_colab_notebook.py`）。
λ が `--lambda-below`（既定 0.25）以上の解は入れません。

```powershell
.\.venv\Scripts\python.exe src/iec.py export --images pearl_earring scream --sweeps Out/lpips_sweeps/hybrid_sweep Out/lpips_sweeps/hybrid_sweep_lambda_small --experiments Out/experiments/shape_rectangle_pearl_scream Out/experiments/shape_mixed_pearl_scream
```

### 記録の分析

```powershell
.\.venv\Scripts\python.exe src/iec_analysis.py Out/iec/logs --output Out/iec/analysis
```

各世代の選択を「選んだ絵 ＞ 選ばなかった絵」の一対比較に分けて、次を出します。

- `evaluation.csv`
  - `rmse_agreement` / `lpips_agreement`：選んだ絵の方が元の絵に近かった（RMSE・LPIPSが小さかった）割合です。0.5ならその指標は好みを表していません。p値は二項検定です。同じ世代の対は絵を共有しているので、p値は甘めになります。
  - 好みのモデルの正解率：学習に使った対（`fit_accuracy`）、学習に使わなかった世代（`held_out_generation_accuracy`）、もう1枚の絵（`train_*_test_*`）、他の参加者のモデル（`model_of_*`）で測ります。
- `coefficients.csv` / `coefficients.png`：好みのモデル（Bradley–Terry、L2正則化つきのロジスティック回帰）の重みです。特徴量を標準化しているので、1標準偏差あたりの重みとして比べられます。特徴量は、作風の値、もとになる解（λ、長方形、混在）、元の絵とのRMSE・LPIPS、エッジの量、色の鮮やかさ（Hasler–Süsstrunk）、明るさです。
- `favorites.png`：各参加者が最後の世代で選んだ絵です。
- `pictures.csv` / `pairs.csv`：表示した絵の特徴量と、一対比較の特徴量の差です。

LPIPSの計算には torch と lpips が要ります。無い場合は `--no-lpips` を付けてください。

記録には表示した絵の作風の値（`params`）が残っているので、分析はその値で絵を描き直します。
範囲を狭める前の記録も正しく読めますが、作風の幅が違うので、狭めた後の記録とは分けて分析してください。

好みの分かっている仮想の参加者で、分析が好みを取り出せることを確かめています（`iec_analysis.simulate_log`、`tests/test_iec.py`）。
彩度の高い絵を好む参加者では彩度の重みが最大になり、元の絵に近い絵を好む参加者ではRMSEの重みが負になり、RMSEの小さい方を選んだ割合も0.7を超えました。
