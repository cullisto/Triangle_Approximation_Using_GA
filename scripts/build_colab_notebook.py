"""Bundle the current code and example images into a self-contained Colab notebook."""

import base64
import copy
import gzip
import hashlib
import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[1]


def markdown(text):
    return {"cell_type": "markdown", "metadata": {}, "source": textwrap.dedent(text).strip().splitlines(True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": textwrap.dedent(text).strip().splitlines(True)}


def save_notebook(cells, filename, gpu=True):
    cells[2]["metadata"] = {"cellView": "form", "collapsed": True}
    for index, cell in enumerate(cells):
        cell["id"] = f"cell-{index:02d}"
    notebook = {"nbformat": 4, "nbformat_minor": 5,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                             "language_info": {"name": "python"}, **({"accelerator": "GPU"} if gpu else {})}, "cells": cells}
    destination = ROOT / "notebooks" / filename
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(destination)


def build_sweep_notebook(install, setup, hybrid=False):
    cells = [markdown("""
        # LPIPS：世代数・三角形数を変えた比較実験

        学習済みLPIPS v0.1（AlexNet）を目的関数にして、世代数×三角形数×シード×参照画像の全組み合わせを実行します。
        GPUランタイムを選び、上から実行してください。設定セルのリストを変更するだけで実験条件を変えられます。
        ソースと同梱2画像、および各画像のグレースケール版を内蔵しています。美的評価は扱いません。

        既定は **[100, 200]世代 × [50, 100]三角形 × 3シード × 2画像 = 24条件** です。
        提供されたT4の計測（50候補の描画＋推論17.428717ms）では合計約78分が参考値です。
        交叉・突然変異・保存・モデル初期化などの時間は別途かかります。実行環境によって変動します。
        すでに速度計測済みなので、再計測は標準で省略します。

        各条件は独立した新規探索です。世代予算は交叉・突然変異のスケジュールにも使われるので、
        100世代の実行と200世代の先頭100世代は同じ探索にはなりません。
        """), copy.deepcopy(install), copy.deepcopy(setup), markdown("""
        ## 1. 条件を設定

        `GENERATION_COUNTS`、`TRIANGLE_COUNTS`、`SEEDS`、`IMAGES` の直積を実行します。
        すべての世代数は `ELITE_COUNT` より大きくしてください。画像サイズ・集団数・LPIPSは条件間で固定します。

        グレースケール版を使う場合は `IMAGES` を
        `["img/pearl_earring_grayscale.png", "img/scream_grayscale.png"]` に変更します。
        安田講堂（`img/yasuda_auditorium.jpg`、グレースケール版 `img/yasuda_auditorium_grayscale.png`）も内蔵しています。
        横長（3:2）なので、使う場合は `WIDTH = 150`、`HEIGHT = 100` にすると縦横比を保てます。

        切断後も結果を残すには、Google Driveをマウントした上で `OUTPUT_ROOT` をDrive内のフォルダに変更してください。
        再開時は前と同じ設定で `RESUME_OUTPUT` に元の出力ディレクトリを指定します。
        完了済みの実験は再利用し、中断した実験は同じシードから最初からやり直します。世代途中からの厳密な復元ではありません。
        """), code("""
        GENERATION_COUNTS = [100, 200]
        TRIANGLE_COUNTS = [50, 100]
        SEEDS = [0, 1, 2]
        IMAGES = ["img/pearl_earring.jpg", "img/scream.jpg"]
        POPULATION = 50
        ELITE_COUNT = 10
        WIDTH = 100
        HEIGHT = 100
        DEVICE = "cuda"
        LPIPS_NET = "alex"
        LPIPS_BATCH_SIZE = 50
        TORCH_THREADS = 4
        OPERATORS = "improved"  # 授業配布版の交叉・突然変異と比べる場合は "legacy"
        SHAPE_MODE = "triangle"  # "rectangle"（長方形のみ）、"mixed"（遺伝子で三角形か長方形を選ぶ）
        REMEASURE = False
        ESTIMATED_POPULATION_MS = 17.428717  # T4 / 100x100 / 50候補 / バッチ50の参考値
        OUTPUT_ROOT = "Out/lpips_sweeps"
        RESUME_OUTPUT = ""  # 再開する場合は元のディレクトリのパス

        import subprocess
        from datetime import datetime, timezone
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        sweep_output = Path(RESUME_OUTPUT) if RESUME_OUTPUT else Path(OUTPUT_ROOT) / stamp
        print("出力先:", sweep_output.resolve())
        print("現在のGPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CUDA unavailable")
        print("参考計測: Tesla T4 / 描画と50候補の推論17.428717ms。異なるGPUでは速度も変わります。")
        if (POPULATION, WIDTH, HEIGHT, LPIPS_BATCH_SIZE, LPIPS_NET) != (50, 100, 100, 50, "alex"):
            if not REMEASURE:
                ESTIMATED_POPULATION_MS = None
                print("計測と異なる設定です。時間推定が必要ならREMEASURE=Trueにしてください。")
        """), markdown("""
        ## 2. 任意：同じ条件で速度を再計測

        `REMEASURE=True` のときだけ、設定したデバイス・画像サイズ・集団数・バッチで計測し、時間の推定値を更新します。
        """), code("""
        if REMEASURE:
            benchmark_output = f"Out/benchmarks/sweep_{stamp}.json"
            subprocess.run([sys.executable, "src/benchmark_lpips.py", "--device", DEVICE,
                            "--net", LPIPS_NET, "--batch-sizes", str(LPIPS_BATCH_SIZE),
                            "--population", str(POPULATION), "--width", str(WIDTH), "--height", str(HEIGHT),
                            "--threads", str(TORCH_THREADS), "--image", IMAGES[0],
                            "--repeats", "10", "--warmup", "3", "--output", benchmark_output], check=True)
            measured = json.loads(Path(benchmark_output).read_text(encoding="utf-8"))
            ESTIMATED_POPULATION_MS = measured["measurements"][0]["render_and_score"]["median_ms"]
        """), markdown("""
        ## 3. 実験数と参考時間を確認
        """), code("""
        def sweep_command():
            command = [sys.executable, "src/lpips_sweep.py",
                       "--generations", *map(str, GENERATION_COUNTS),
                       "--shapes", *map(str, TRIANGLE_COUNTS),
                       "--seeds", *map(str, SEEDS), "--images", *IMAGES,
                       "--population", str(POPULATION), "--elite-count", str(ELITE_COUNT),
                       "--width", str(WIDTH), "--height", str(HEIGHT), "--device", DEVICE,
                       "--lpips-net", LPIPS_NET, "--lpips-batch-size", str(LPIPS_BATCH_SIZE),
                       "--torch-threads", str(TORCH_THREADS), "--operators", OPERATORS,
                       "--shape-mode", SHAPE_MODE,
                       "--output", str(sweep_output)]
            if ESTIMATED_POPULATION_MS is not None:
                command += ["--population-ms", str(ESTIMATED_POPULATION_MS)]
            if RESUME_OUTPUT:
                command.append("--resume")
            return command

        subprocess.run([*sweep_command(), "--plan-only"], check=True)
        """), markdown("""
        ## 4. LPIPSの全条件を実行

        1ワーカーで順に実行し、GPUモデルの競合を避けます。30秒ごとに進行中の世代を表示します。
        各実験が終わるたびに `progress.json`、`summary.csv`、`aggregate.csv` を更新します。
        完了した世代数・三角形数ごとに比較画像と収束曲線を保存します。
        """), code("""
        if DEVICE == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("GPUランタイムを選択してください。CPUで実行する場合はDEVICE='cpu'に変更します。")
        subprocess.run(sweep_command(), check=True)
        """), markdown("""
        ## 5. 結果を確認

        世代数×三角形数ごとにシード平均・標準偏差を集計します。ヒートマップは各シードの探索中最良LPIPSの平均です。
        シード数が不足する途中の条件は、ヒートマップではpendingと表示します。
        """), code("""
        import pandas as pd
        from IPython.display import Image, display
        aggregate = pd.read_csv(sweep_output / "aggregate.csv")
        display(aggregate[["image", "generations", "shapes", "n", "best_lpips_mean", "best_lpips_std",
                           "final_lpips_mean", "seconds_mean"]])
        for image in IMAGES:
            grid = sweep_output / f"lpips_grid_{Path(image).stem}.png"
            if grid.is_file():
                display(Image(filename=str(grid)))
        """), code("""
        SHOW_GENERATIONS = GENERATION_COUNTS[0]
        SHOW_TRIANGLES = TRIANGLE_COUNTS[0]
        figures = sweep_output / "figures" / f"g_{SHOW_GENERATIONS}_shapes_{SHOW_TRIANGLES}"
        for image in IMAGES:
            comparison = figures / f"comparison_{Path(image).stem}_best.png"
            if comparison.is_file():
                display(Image(filename=str(comparison)))
        """), markdown("""
        ## 6. ダウンロード

        最良解・最終解の画像と遺伝子、全世代のログ、条件ごとの比較図・収束曲線、CSV、実行時ソースを保存します。
        以下は出力フォルダだけをZIPにし、モデルのダウンロードキャッシュを含めません。
        """), code("""
        import zipfile
        from google.colab import files
        archive = workspace / f"lpips_sweep_results_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            for path in sweep_output.rglob("*"):
                if path.is_file():
                    bundle.write(path, arcname=str(Path("lpips_sweep") / path.relative_to(sweep_output)))
        files.download(str(archive))
        """)]
    if hybrid:
        configure_hybrid_notebook(cells)
    save_notebook(cells, "hybrid_sweep_colab.ipynb" if hybrid else "lpips_sweep_colab.ipynb")


def configure_hybrid_notebook(cells):
    cells[0] = markdown("""
        # RMSE/255とLPIPS：混合重みλの比較実験

        **L = (1−λ) × RMSE/255 + λ × LPIPS** を最小化します。
        λ=0は正規化RMSE、λ=1はLPIPS単独です。λ=0では探索中のLPIPS推論を省きます。
        すべてのλの結果を比較できるよう、各実験の最良解・最終解は共通のLPIPSでも採点します。
        学習済みAlexNetを固定し、GPU1ワーカーで各λを同じシードから独立に実行します。

        既定は **1画像 × 100世代 × 三角形100枚 × 3シード × λ4通り = 12実験** です。
        元画像とグレースケール版、ソースを内蔵しています。GPUランタイムで上から実行してください。
        λ以外の探索手順・条件を揃え、今回の実験では美的な好ましさを評価しません。

        異なるλの混合値Lは別の目的関数なので、その大小だけで最良λを選ばないでください。
        共通のRMSE/255・LPIPSと比較画像でトレードオフを確認します。
        """)
    cells[3] = markdown("""
        ## 1. 比較条件を設定

        `LAMBDAS`、`GENERATION_COUNTS`、`TRIANGLE_COUNTS`、`SEEDS`、`IMAGES` の直積を実行します。
        λは重複のない0〜1の値、すべての世代数は `ELITE_COUNT` より大きい値にします。
        参照画像をグレースケールにしても、三角形の色は既存実装と同じRGBで探索します。
        安田講堂（`img/yasuda_auditorium.jpg` / `img/yasuda_auditorium_grayscale.png`）も内蔵しています。
        横長（3:2）なので、使う場合は `WIDTH = 150`、`HEIGHT = 100` にすると縦横比を保てます。

        途中結果を永続化する場合はDriveをマウントして `OUTPUT_ROOT` をDrive内に指定してください。
        同じ条件・ソース・ライブラリで `RESUME_OUTPUT` に元のフォルダを指定すると完了済み実験を再利用します。
        中断した実験は同じシードから最初からやり直します。
        """)
    cells[4] = code("""
        LAMBDAS = [0.0, 0.25, 0.5, 1.0]
        GENERATION_COUNTS = [100]
        TRIANGLE_COUNTS = [100]
        SEEDS = [0, 1, 2]
        IMAGES = ["img/pearl_earring_grayscale.png"]
        POPULATION = 50
        ELITE_COUNT = 10
        WIDTH = 100
        HEIGHT = 100
        DEVICE = "cuda"
        LPIPS_NET = "alex"
        LPIPS_BATCH_SIZE = 50
        TORCH_THREADS = 4
        OPERATORS = "improved"  # 授業配布版の交叉・突然変異と比べる場合は "legacy"
        SHAPE_MODE = "triangle"  # "rectangle"（長方形のみ）、"mixed"（遺伝子で三角形か長方形を選ぶ）
        REMEASURE = False
        ESTIMATED_POPULATION_MS = 17.428717  # LPIPS単独のT4参考値（混合RMSE項の追加コストは未計測）
        OUTPUT_ROOT = "Out/hybrid_sweeps"
        RESUME_OUTPUT = ""

        import subprocess
        from datetime import datetime, timezone
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        sweep_output = Path(RESUME_OUTPUT) if RESUME_OUTPUT else Path(OUTPUT_ROOT) / stamp
        print("出力先:", sweep_output.resolve())
        print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CUDA unavailable")
        print("推定は全λにLPIPS単独の計測値を適用した参考値です。λ=0の探索ではLPIPSを省略します。")
        if (POPULATION, WIDTH, HEIGHT, LPIPS_BATCH_SIZE, LPIPS_NET) != (50, 100, 100, 50, "alex") and not REMEASURE:
            ESTIMATED_POPULATION_MS = None
        """)
    cells[5] = markdown("""
        ## 2. 任意：LPIPS部分の速度を再計測

        `REMEASURE=True` のときだけLPIPSの描画＋評価時間を計測します。
        混合RMSE項、GAの管理処理、保存時間は推定に含まれません。
        """)
    cells[8] = code("""
        def sweep_command():
            command = [sys.executable, "src/lpips_sweep.py", "--lambdas", *map(str, LAMBDAS),
                       "--generations", *map(str, GENERATION_COUNTS), "--shapes", *map(str, TRIANGLE_COUNTS),
                       "--seeds", *map(str, SEEDS), "--images", *IMAGES,
                       "--population", str(POPULATION), "--elite-count", str(ELITE_COUNT),
                       "--width", str(WIDTH), "--height", str(HEIGHT), "--device", DEVICE,
                       "--lpips-net", LPIPS_NET, "--lpips-batch-size", str(LPIPS_BATCH_SIZE),
                       "--torch-threads", str(TORCH_THREADS), "--operators", OPERATORS,
                       "--shape-mode", SHAPE_MODE,
                       "--output", str(sweep_output)]
            if ESTIMATED_POPULATION_MS is not None:
                command += ["--population-ms", str(ESTIMATED_POPULATION_MS)]
            if RESUME_OUTPUT:
                command.append("--resume")
            return command

        subprocess.run([*sweep_command(), "--plan-only"], check=True)
        """)
    cells[9] = markdown("""
        ## 4. 全λの実験を実行

        各λを独立した初期集団から実行し、結果を別々に保存します。
        30秒ごとに現在の世代を表示し、実験が完了するたびにCSVと進捗を更新します。
        """)
    cells[11] = markdown("""
        ## 5. 共通指標と画像で比較

        「best」は各λ自身の混合目的関数が最小になった画像を意味します。
        RMSEとLPIPSそれぞれの独立した最小値ではありません。
        λごとのシード平均・標準偏差と、同じ最良画像のRMSE/255・LPIPSを表示します。
        収束曲線の混合値はλごとに別のパネルで確認してください。
        """)
    cells[12] = code("""
        import pandas as pd
        from IPython.display import Image, display
        aggregate = pd.read_csv(sweep_output / "aggregate.csv")
        display(aggregate[["image", "generations", "shapes", "lambda", "n", "best_rmse_normalized_mean",
                           "best_lpips_mean", "best_hybrid_mean", "best_hybrid_std", "seconds_mean"]])
        for generations in GENERATION_COUNTS:
            for triangles in TRIANGLE_COUNTS:
                figures = sweep_output / "figures" / f"g_{generations}_shapes_{triangles}"
                for image in IMAGES:
                    tradeoff = figures / f"lambda_tradeoff_{Path(image).stem}.png"
                    if tradeoff.is_file():
                        display(Image(filename=str(tradeoff)))
        """)
    cells[14] = markdown("""
        ## 6. 結果をダウンロード

        λ別の画像・遺伝子・ログ、共通指標のCSV、比較画像・収束曲線・トレードオフ図、実行時ソースをZIPにします。
        モデルのダウンロードキャッシュは含めません。
        """)
    cells[15] = code("""
        import zipfile
        from google.colab import files
        archive = workspace / f"hybrid_sweep_results_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            for path in sweep_output.rglob("*"):
                if path.is_file():
                    bundle.write(path, arcname=str(Path("hybrid_sweep") / path.relative_to(sweep_output)))
        files.download(str(archive))
        """)


def main():
    sources = {f"src/{name}": (ROOT / "src" / name).read_text(encoding="utf-8") for name in
               ("sample.py", "experiment.py", "lpips_loss.py", "hybrid_loss.py", "benchmark_lpips.py", "lpips_sweep.py")}
    images = {f"img/{name}": base64.b64encode((ROOT / "img" / name).read_bytes()).decode("ascii")
              for name in ("pearl_earring.jpg", "scream.jpg", "yasuda_auditorium.jpg",
                           "pearl_earring_grayscale.png", "scream_grayscale.png", "yasuda_auditorium_grayscale.png")}
    hashes = {path: hashlib.sha256(text.encode("utf-8")).hexdigest() for path, text in sources.items()}
    hashes.update({path: hashlib.sha256(base64.b64decode(data)).hexdigest() for path, data in images.items()})
    cells = [markdown("""
        # LPIPSによる三角形近似：速度計測と比較実験

        このノートブックはソースと同梱2画像、および各画像のグレースケール版を内蔵しています。
        リポジトリの公開や別ファイルのアップロードは不要です。
        ColabのGPUランタイムを選び、上から実行してください。CPUランタイムでも計測できます。
        学習済みLPIPS v0.1（AlexNet）を固定して利用し、学習は行いません。

        まずCPUと利用可能なGPUで速度を測定します。長いGA実験は設定を変更するまで実行しません。
        初回のモデル取得・読み込み時間は定常推論時間と分けて記録します。
        GPUの種類や利用可能時間はColabの割り当てによって変わります。
        実行時のデバイス・ライブラリ・条件はJSONに保存します。
        [LPIPS公式実装](https://github.com/richzhang/PerceptualSimilarity) /
        [Colabのリソース制限](https://research.google.com/colaboratory/faq.html)
        """), code("""
        %pip install -q lpips opencv-python-headless pandas matplotlib tqdm
        """)]
    setup = """# @title 実験コードと画像を展開
import base64, hashlib, json, os, sys
from pathlib import Path
workspace = Path("/content/triangle_lpips_workspace") if Path("/content").is_dir() else Path.cwd() / "triangle_lpips_workspace"
workspace.mkdir(parents=True, exist_ok=True)
"""
    setup += "sources = " + repr(sources) + "\n"
    setup += "images = " + repr(images) + "\n"
    setup += "bundled_sha256 = " + repr(hashes) + "\n"
    setup += """for relative, text in sources.items():
    path = workspace / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline=chr(10))
for relative, data in images.items():
    path = workspace / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(base64.b64decode(data))
for relative, expected in bundled_sha256.items():
    assert hashlib.sha256((workspace / relative).read_bytes()).hexdigest() == expected
os.chdir(workspace)
sys.path.insert(0, str(workspace / "src"))
print("Workspace:", workspace)
import torch
print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
"""
    cells += [code(setup), markdown("""
        ## 1. CPU/GPUの計測

        画像100×100、候補50個について、バッチサイズ1・10・50を比較します。
        参照画像の特徴をキャッシュし、勾配計算を無効にします。GPUでは計時前後に同期します。
        公式forwardとの数値一致も確認します。

        標準条件は100世代×100三角形×50候補＝50万候補評価です。
        同じ三角形の50候補はまとめられますが、次の三角形は直前の選択結果に依存します。
        100世代換算は代表的な候補集団での推定です。交叉・突然変異・ログ・ファイル保存などは含みません。
        CPU/GPUの完全なビット一致は前提にせず、推論設定を固定して比較してください。
        """), code("""
        import subprocess
        from datetime import datetime, timezone
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        benchmark_results = []
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            destination = f"Out/benchmarks/colab_{device}_{stamp}.json"
            subprocess.run([sys.executable, "src/benchmark_lpips.py", "--device", device,
                            "--repeats", "10", "--warmup", "3", "--output", destination], check=True)
            benchmark_results.append(destination)
        """), code("""
        import pandas as pd
        rows = []
        for filename in benchmark_results:
            report = json.loads(Path(filename).read_text(encoding="utf-8"))
            for value in report["measurements"]:
                rows.append({"device": report["loss"]["device"], "gpu": report["gpu"],
                             "batch_size": value["batch_size"],
                             "50候補の推論ms": value["scoring"]["median_ms"],
                             "描画と推論ms": value["render_and_score"]["median_ms"],
                             "100世代換算分": value["estimated_render_and_score_seconds"] / 60,
                             "GPU割当ピークMB": value["peak_cuda_allocated_mb"]})
        display(pd.DataFrame(rows))
        """), markdown("""
        ## 2. 任意：10世代のLPIPS試走

        `RUN_PILOT = True` にすると、少女の画像・シード0で10世代だけ試走します。
        エリート数は5です。100世代の既存結果と同じ探索予算の比較には使わず、実行時間と動作を確認します。
        """), code("""
        RUN_PILOT = False
        pilot_output = None
        if RUN_PILOT:
            pilot_output = f"Out/experiments/lpips_pilot_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
            subprocess.run([sys.executable, "src/experiment.py", "--losses", "lpips",
                            "--images", "img/pearl_earring.jpg", "--seeds", "0", "-g", "10", "-e", "5",
                            "--device", "auto", "--workers", "1", "--output", pilot_output], check=True)
            from IPython.display import Image
            display(Image(filename=str(Path(pilot_output) / "comparison_pearl_earring_best.png")))
        else:
            print("試走は未実行です。必要ならRUN_PILOTをTrueにしてください。")
        """), markdown("""
        ## 3. 任意：同じ探索予算で比較

        `RUN_FULL = True` にすると、2画像×RMSE・MAE・LPIPS×3シードの18条件を実行します。
        各100世代、三角形100枚、集団50、エリート10、100×100画素です。
        RMSEとMSEは同順位なので、ここでは重複するMSEを省きます。
        GPUでの競合を避けるため1ワーカーにします。すべての最良解・最終解を共通のLPIPSでも評価します。

        LPIPS最小化が三角形近似でも人間の「似ている」に合うかは未検証です。
        この実験の後、指標名を伏せて参照画像とA/Bの近さを人に比較してもらう必要があります。
        美的な好ましさは今回の評価対象にしません。
        """), code("""
        RUN_FULL = False
        full_output = None
        if RUN_FULL:
            full_output = f"Out/experiments/lpips_comparison_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
            subprocess.run([sys.executable, "src/experiment.py", "--losses", "rmse", "mae", "lpips",
                            "--seeds", "0", "1", "2", "--device", "auto", "--workers", "1",
                            "--output", full_output], check=True)
            display(pd.read_csv(Path(full_output) / "aggregate.csv"))
        else:
            print("本実験は未実行です。計測結果を確認してからRUN_FULLをTrueにしてください。")
        """), markdown("""
        ## 4. 結果のダウンロード

        以下で計測JSONと実施済みの実験結果をZIPにします。モデルのダウンロードキャッシュは含めません。
        Colabのランタイムが削除されるとローカルファイルも消えるので、必要な結果を取得してください。
        """), code("""
        import zipfile
        from google.colab import files
        archive = workspace / f"lpips_results_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.zip"
        selected = [Path(filename) for filename in benchmark_results]
        for directory in (pilot_output, full_output):
            if directory:
                selected.extend(path for path in Path(directory).rglob("*") if path.is_file())
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            for path in selected:
                bundle.write(path, arcname=str(path))
        files.download(str(archive))
        """)]
    save_notebook(cells, "lpips_colab.ipynb")
    build_sweep_notebook(cells[1], cells[2])
    build_sweep_notebook(cells[1], cells[2], hybrid=True)
    build_iec_notebook()


IEC_IMAGES = ("pearl_earring.jpg", "scream.jpg")


def build_iec_notebook():
    """Notebook for participants of the interactive evolution (no GPU, no installs)."""
    sources = {f"src/{name}": (ROOT / "src" / name).read_text(encoding="utf-8") for name in ("iec.py", "iec_ui.py")}
    images = {f"img/{name}": base64.b64encode((ROOT / "img" / name).read_bytes()).decode("ascii") for name in IEC_IMAGES}
    bases = (ROOT / "data" / "iec_bases.json").read_bytes()
    hashes = {path: hashlib.sha256(text.encode("utf-8")).hexdigest() for path, text in sources.items()}
    hashes.update({path: hashlib.sha256(base64.b64decode(data)).hexdigest() for path, data in images.items()})
    hashes["data/iec_bases.json"] = hashlib.sha256(bases).hexdigest()
    bases_gzip = base64.b64encode(gzip.compress(bases, mtime=0)).decode("ascii")
    setup = """# @title 準備（このセルは中身を見なくて構いません）
import base64, gzip, hashlib, json, os, random, sys
from pathlib import Path
workspace = Path("/content/triangle_iec_workspace") if Path("/content").is_dir() else Path.cwd() / "triangle_iec_workspace"
workspace.mkdir(parents=True, exist_ok=True)
"""
    setup += "sources = " + repr(sources) + "\n"
    setup += "images = " + repr(images) + "\n"
    setup += "bases_gzip = " + repr(bases_gzip) + "\n"
    setup += "bundled_sha256 = " + repr(hashes) + "\n"
    setup += """for relative, text in sources.items():
    path = workspace / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline=chr(10))
for relative, data in images.items():
    path = workspace / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(base64.b64decode(data))
(workspace / "data").mkdir(exist_ok=True)
(workspace / "data/iec_bases.json").write_bytes(gzip.decompress(base64.b64decode(bases_gzip)))
for relative, expected in bundled_sha256.items():
    assert hashlib.sha256((workspace / relative).read_bytes()).hexdigest() == expected, relative
os.chdir(workspace)
sys.path.insert(0, str(workspace / "src"))
import iec, iec_ui
bases = iec.load_bases("data/iec_bases.json")
print("準備ができました。")
"""
    cells = [markdown("""
        # 三角形の作品を選ぶ実験（対話型進化）

        名画を三角形などの図形で描いた作品が、1画面に9枚表示されます。
        **作品として美しい・好きだと思うものを1〜3枚**選んで「次の世代へ」を押してください。
        選んだ作品をもとに次の9枚が作られ、だんだんあなたの好みに近づいていきます。
        元の絵に似ているかどうかは気にしなくて構いません。

        - 絵は2枚で、それぞれ10回選びます（全部で10分ほど）。
        - 上のメニューの「ランタイム」→「すべてのセルを実行」で始められます。GPUは不要です。
        - 記録されるのは、入力した名前（ニックネームで構いません）、表示された作品、選んだ作品、選ぶのにかかった時間だけです。
        """), code("""
        # 動作確認：Colabには必要なライブラリが入っています
        import cv2, numpy, ipywidgets
        print("OK")
        """)]
    cells += [code(setup), markdown("""
        ## 設定

        実験する人が変更する場所です。参加する方はそのまま実行してください。
        絵の順番は参加者ごとにランダムに決まります。
        """), code("""
        IMAGES = ["pearl_earring", "scream"]
        GENERATIONS = 10        # 1枚の絵で選ぶ回数
        POPULATION = 9          # 1画面の作品数
        MAX_SELECTED = 3        # 1回に選べる最大枚数
        SHOW_TARGET = True      # 元の絵を横に表示する
        image_order = random.sample(IMAGES, len(IMAGES))
        """), markdown("""
        ## 実験

        名前を入力して「開始」を押してください。終わると「終了です」と表示されます。
        """), code("""
        app = iec_ui.IECApp(bases, image_order, log_dir="iec_logs", generations=GENERATIONS, population=POPULATION,
                            max_selected=MAX_SELECTED, show_target=SHOW_TARGET)
        app.show()
        """), markdown("""
        ## 記録のダウンロード

        「終了です」と表示されたら、次のセルを実行してください。記録のファイル（JSON）がダウンロードされるので、実験をお願いした人に送ってください。
        """), code("""
        if app.saved_path is None:
            print("まだ終わっていません。上の実験を最後まで進めてください。")
        else:
            print("記録:", app.saved_path)
            try:
                from google.colab import files
                files.download(str(app.saved_path))
            except ImportError:
                pass
        """)]
    save_notebook(cells, "iec_colab.ipynb", gpu=False)


if __name__ == "__main__":
    main()
