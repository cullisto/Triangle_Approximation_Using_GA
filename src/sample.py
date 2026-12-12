import numpy as np
import time
import random
import json
import os
import argparse
import copy
import pandas as pd
import matplotlib.pyplot as plt
import cv2
from tqdm import tqdm

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def loss_rmse(target, approx):
    """平均2乗誤差の平方根（従来の評価）"""
    d = target.astype(np.float64) - approx.astype(np.float64)
    return float(np.sqrt(np.mean(d ** 2)))


def loss_mse(target, approx):
    """2乗誤差（平均2乗誤差）"""
    d = target.astype(np.float64) - approx.astype(np.float64)
    return float(np.mean(d ** 2))


def loss_mae(target, approx):
    """絶対値誤差（平均絶対誤差）"""
    d = target.astype(np.float64) - approx.astype(np.float64)
    return float(np.mean(np.abs(d)))


LOSS_FUNCTIONS = {
    "rmse": loss_rmse,
    "mse": loss_mse,
    "mae": loss_mae,
}

PERCEPTUAL_OBJECTIVES = ("lpips", "hybrid")
OBJECTIVE_NAMES = [*LOSS_FUNCTIONS, *PERCEPTUAL_OBJECTIVES]


def create_loss(name, device="auto", net="alex", batch_size=50, threads=4, mix_lambda=0.5, perceptual=None):
    if name == "hybrid":
        from hybrid_loss import HybridLoss
        return HybridLoss(mix_lambda=mix_lambda, device=device, net=net, batch_size=batch_size,
                          threads=threads, perceptual=perceptual)
    if name == "lpips":
        from lpips_loss import LPIPSLoss
        return LPIPSLoss(device=device, net=net, batch_size=batch_size, threads=threads)
    return LOSS_FUNCTIONS[name]


OPERATOR_NAMES = ("improved", "legacy")
# 図形の種類。mixed では遺伝子の末尾に1次元を足し、その値で三角形か長方形かを選ぶ
SHAPE_MODES = ("triangle", "rectangle", "mixed")
SHAPE_TYPE_GENE = 9   # mixed での形の遺伝子の位置（形6次元＋色3次元の直後）


class triangleGA:
    # Setting=[Name, MaxGeneration, Population, EliteCount, GenesShapeDimension, GenesColorDimension, w_aim, h_aim, ImgPath, ShapeNum, UsePrev]
    # loss: LOSS_FUNCTIONS のキー（"rmse", "mse", "mae"）か、(target, approx) -> float の関数
    # operators: "improved"（修正版の交叉・突然変異）か "legacy"（授業配布版のまま）
    #
    # 授業配布版の演算子には次の問題がある（legacyとして比較用に残す）。
    # - 交叉: 親を適応度順ではなく並べ替え前の配列の先頭付近から選ぶ。エリートは配列の末尾にあるので親にならない。
    # - 突然変異: 0〜1の乱数を足して1の剰余をとるため、一様乱数による引き直しと同じで微調整ができない。
    # 修正版の設定（改良の必要があればここを変える）
    CrossoverRate = 0.3   # 子の各次元を2番目の親から受け継ぐ確率（一様交叉）
    MutationRate = 0.4    # 子の各次元にガウス摂動を加える確率
    SigmaStart = 0.16     # ガウス摂動の標準偏差の開始値（遺伝子は0〜1の範囲）
    SigmaEnd = 0.01       # 最終世代での標準偏差。開始値から世代に比例して線形に小さくする
    ImmigrantRate = 0.1   # 多様性維持のため、毎世代ランダムに作り直す子の割合
    #
    # shape_mode: 図形の種類
    # - "triangle": 三角形のみ（従来どおり。遺伝子9次元）
    # - "rectangle": 軸に平行な長方形のみ。形の6次元のうち先頭4次元（中心x, y, 半幅, 半高さ）を使う
    # - "mixed": 遺伝子を1次元増やし（10次元）、その値が0.5未満なら三角形、0.5以上なら長方形
    # 長方形1枚は三角形と同じく1枚と数える（面積の上限や形のパラメータ数は異なる）
    ShapeMode = "triangle"

    def __init__(self, Setting, loss="rmse", seed=None, output_root=None, operators="improved",
                 shape_mode="triangle"):
        if operators not in OPERATOR_NAMES:
            raise ValueError(f"未知の演算子です: {operators}（選択肢: {', '.join(OPERATOR_NAMES)}）")
        if shape_mode not in SHAPE_MODES:
            raise ValueError(f"未知の図形モードです: {shape_mode}（選択肢: {', '.join(SHAPE_MODES)}）")
        self.Operators = operators
        self.ShapeMode = shape_mode
        self.Seed = seed
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        if isinstance(loss, str) and loss in PERCEPTUAL_OBJECTIVES:
            loss = create_loss(loss)
        if callable(loss):
            self.loss_func = loss
            self.LossName = getattr(loss, "__name__", "custom")
        else:
            if loss not in LOSS_FUNCTIONS:
                raise ValueError(f"未知の目的関数です: {loss}（選択肢: {', '.join(LOSS_FUNCTIONS)}）")
            self.loss_func = LOSS_FUNCTIONS[loss]
            self.LossName = loss
        self.Name = Setting[0]
        self.MaxGeneration = Setting[1]
        self.Population = Setting[2]
        self.EliteCount = Setting[3]
        self.GenesShapeDimension = Setting[4]
        self.GenesColorDimension = Setting[5]
        self.GenesDimension = self.GenesShapeDimension + self.GenesColorDimension
        if self.ShapeMode == "mixed":
            if self.GenesDimension != SHAPE_TYPE_GENE:
                raise ValueError("mixed は形6次元・色3次元の遺伝子を前提にしています")
            self.GenesDimension += 1
        #画像サイズ
        self.w_aim = Setting[6]
        self.h_aim = Setting[7]
        self.ImgPath = os.path.join(ROOT_DIR, Setting[8])  # 絶対パスならそのまま使われる
        self.ShapeNum = Setting[9]
        self.UsePrev = Setting[10]

        self.OutDir = os.path.join(output_root or os.path.join(ROOT_DIR, "Out"), self.Name)
        if (os.path.exists(self.OutDir)):
            with open(os.path.join(self.OutDir, "count.txt"), 'r') as fp:
                self.count = int(fp.read())
            prev_count = 0
            with open(os.path.join(self.OutDir, str(self.count), "count.txt"), "r") as fp:
                prev_count = int(fp.read())
            with open(os.path.join(self.OutDir, str(self.count), str(prev_count)+".json"), "r") as fp:
                self.json_loaded = json.load(fp)
                self.TotalGen = self.json_loaded["TotalGen"] if self.UsePrev else 0
        else:
            os.makedirs(self.OutDir, exist_ok=True)
            self.count = 0
            self.TotalGen = 0

        if self.UsePrev and not hasattr(self, "json_loaded"):
            raise FileNotFoundError("再開する結果がありません: " + self.OutDir)
        if self.UsePrev and self.json_loaded.get("shape_mode", "triangle") != self.ShapeMode:
            raise ValueError("前回と図形モードが違うため再開できません: "
                             f"{self.json_loaded.get('shape_mode', 'triangle')} → {self.ShapeMode}")

        print("\n GA start!! \n")


    # GAを始める関数（というか、この中に処理ほとんど書いてるからmain関数みたいなもの？）
    def Start_GA(self):
        start = time.perf_counter()
        # 現在の世代
        self.generation = 1
        # 世代の停滞値
        self.Stagnation = 0
        # 一番適応度の良い遺伝子の軌跡
        top_genes_set = list()
        print("------------------------ Aim Img ------------------------")
        #画像読み込みと表示
        self.img = cv2.imread(self.ImgPath)
        if self.img is None:
            raise FileNotFoundError("画像を読み込めません: " + self.ImgPath)
        self.img = cv2.cvtColor(self.img, cv2.COLOR_BGR2RGB)
        self.img = cv2.resize(self.img, (self.w_aim, self.h_aim))
        print("---------------------------------------------------------")
        print("------------------------ Initialize ------------------------")
        #マスター画像
        self.img_origin = np.ones((self.h_aim, self.w_aim, 3), np.uint8) * 128
        if (self.UsePrev):
            print("Loaded "+os.path.join(self.OutDir, str(self.count)))
            img_tmp = copy.deepcopy(self.img_origin)
            self.genes_set = list()
            for i in range(self.ShapeNum):
                gene_tmp = list()
                for _ in range(self.Population):
                    gene_tmp.append(copy.deepcopy(self.json_loaded["genes"][i]))
                self.genes_set.append(gene_tmp)
                img_tmp = self.make_triangle(img_tmp, self.json_loaded["genes"][i])
            if self.Operators == "legacy":
                self.mutation((self.MaxGeneration-self.EliteCount)*0.7)
            else:
                self.perturb_previous()
            # 前回と目的関数が違っても比較できるよう、今の目的関数で適応度を計算し直す
            self.prev_fit = 1/(self.loss_func(self.img, img_tmp)+1)
            print("previous fitness ("+self.LossName+"): "+str(self.prev_fit))
        else:
            # 初期集団として遺伝子をランダムに作成。
            self.genes_set = self.make_genes()
            self.prev_fit = 0.0
        print("------------------------------------------------------------")
        while(True):
            #　最大世代まで進むと終了
            if self.generation > self.MaxGeneration:
                break
            else:
                print("--------------------- New Gen Start ---------------------")
                gen_start = time.perf_counter()
                # 適応度の評価
                evaluated_data = self.evaluate()
                eval = time.perf_counter()
                # 遺伝子ファイルと適応度を外部に出力
                self.Out_data(evaluated_data)
                out = time.perf_counter()
                # 適応度の高い上位個体を保存
                elite_genes = copy.deepcopy(self.Save_elite(evaluated_data))
                save = time.perf_counter()
                if self.Operators == "legacy":
                    # 交叉させて新しい遺伝子の作成
                    self.genes_set = self.crossover(0)
                    cross = time.perf_counter()
                    # 突然変異を与えて解探索領域を広げる
                    self.mutation()
                else:
                    # 上位個体を親に交叉し、小さなガウス摂動で突然変異させる
                    self.genes_set = self.breed(evaluated_data)
                    cross = time.perf_counter()
                mut = time.perf_counter()
                # エリート遺伝子を加える
                for eli in elite_genes:
                    for i in range(self.ShapeNum):
                        self.genes_set[i].append(eli[i])
                elite = time.perf_counter()
                # 一番適応度の良い個体を保存
                tmp_genes = list()
                for i in range(self.ShapeNum):
                    tmp_genes.append(elite_genes[0][i])
                top_genes_set.append(tmp_genes)
                self.generation +=1
                gen_end = time.perf_counter()
                print()
                print(f"Stagnation: {self.Stagnation}")
                print()
                print(f'eval: {eval - gen_start}')
                print(f'out: {out - eval}')
                print(f'save: {save - out}')
                print(f'cross: {cross - save}')
                print(f'mutation: {mut - cross}')
                print(f'elite: {elite - mut}')
                print()
                print(f"実行時間: {gen_end - gen_start}")
                print(f"合計実行時間: {gen_end - start}")
                print("--------------------- This Gen Ended ---------------------")


    # 遺伝子をランダムに作成。一つの個体に対してself.GenesDimensionの数だけ次元を広げる
    def make_genes(self):
        print("random making of new genes...")
        genes_set = list()
        genes = list()
        tmp = list()
        for shape in range(self.ShapeNum):
            for child in range(self.Population):
                for _ in range(self.GenesDimension):
                    tmp.append(random.random())
                genes.append(tmp)
                tmp = list()
            genes_set.append(genes)
            genes = list()
        print("completed!")
        return genes_set

    def show_best_gene(self, best_genes, best_img):
        diff = self.loss_func(self.img, best_img)
        best_fitness = 1/(diff+1)
        print("fitness = "+str(best_fitness))

        path = os.path.join(self.OutDir, str(self.count+1))
        if self.generation == 1:
            os.makedirs(path, exist_ok=True)
            with open(os.path.join(self.OutDir, "count.txt"), "w") as fp:
                fp.write(str(self.count+1))
        # MaxGeneration/10 世代ごと（と最終世代）に三角近似画像を保存
        save_interval = max(1, self.MaxGeneration // 10)
        if self.generation % save_interval == 0 or self.generation == self.MaxGeneration:
            img_path = os.path.join(path, str(self.generation)+".png")
            cv2.imwrite(img_path, cv2.cvtColor(np.clip(best_img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
            print("saved: "+img_path)
        json_dict = self.make_json(best_genes, best_fitness, diff)
        with open(os.path.join(path, str(self.generation)+'.json'), 'w') as fp:
            json.dump(json_dict, fp, indent=4)
        with open(os.path.join(path, "count.txt"), "w") as fp:
            fp.write(str(self.generation))

        if (best_fitness > self.prev_fit):
            print(f"fitness IMPROVED by {best_fitness - self.prev_fit}")
            self.prev_fit = best_fitness
            self.Stagnation = 0
        elif (best_fitness < self.prev_fit):
            print(f"fitness decreased by {self.prev_fit - best_fitness}")
            self.prev_fit = best_fitness
            self.Stagnation = 0
        else:
            self.Stagnation += 1

        print()
        print("generation: "+str(self.generation)+" / "+str(self.MaxGeneration))


    def make_json(self, best_genes, best_fitness, diff):
        jd = dict()
        jd["fitness"] = best_fitness
        jd["diff"] = diff
        jd["loss"] = self.LossName
        jd["loss_metadata"] = getattr(self.loss_func, "metadata", None)
        jd["operators"] = self.Operators
        jd["shape_mode"] = self.ShapeMode
        jd["seed"] = self.Seed
        jd["image_path"] = self.ImgPath
        jd["use_prev"] = self.UsePrev
        jd["genes"] = best_genes
        jd["MaxGeneration"] = self.MaxGeneration
        jd["Population"] = self.Population
        jd["EliteCount"] = self.EliteCount
        jd["GenesShapeDimension"] = self.GenesShapeDimension
        jd["GenesColorDimension"] = self.GenesColorDimension
        jd["GenesDimension"] = self.GenesDimension
        jd["w_aim"] = self.w_aim
        jd["h_aim"] = self.h_aim
        jd["ShapeNum"] = self.ShapeNum
        jd["TotalGen"] = self.TotalGen + self.generation
        return jd


    # 遺伝子の評価
    def evaluate(self):
        img_tmp = copy.deepcopy(self.img_origin)
        # evaluated_data = [[[1st diff, idx], [2nd diff, idx], ...], ...]
        evaluated_data = list()
        for shape in tqdm(range(self.ShapeNum)):
            diff_list = self.eval_func(self.genes_set[shape], img_tmp)
            evaluated_data.append(diff_list)
            img_tmp = self.make_triangle(img_tmp, self.genes_set[shape][int(diff_list[0][1])])
        best_gene = list()
        for i in range(self.ShapeNum):
            best_gene.append(self.genes_set[i][int(evaluated_data[i][0][1])])
        self.show_best_gene(best_gene, img_tmp)
        return evaluated_data


    # evaluateの補助関数
    # 目標値との差分を計算
    def eval_func(self, genes, img_origin):
        # diff_list = [[diff, idx], ...]
        if hasattr(self.loss_func, "batch"):
            images = np.stack([self.make_triangle(img_origin, genes[i]) for i in range(self.Population)])
            scores = np.asarray(self.loss_func.batch(self.img, images))
            if scores.shape != (self.Population,) or not np.isfinite(scores).all():
                raise ValueError("目的関数のバッチ評価が不正な値を返しました")
            return sorted([[float(score), i] for i, score in enumerate(scores)])
        diff_list = list()
        for i in range(self.Population):
            img_tmp = self.make_triangle(img_origin, genes[i])
            diff = self.loss_func(self.img, img_tmp)
            diff_list.append([diff, i])
        # diffが小さい順にソート
        diff_list.sort()
        return diff_list


    def shape_of(self, genes):
        """遺伝子が表す図形の種類（"triangle" か "rectangle"）。"""
        if self.ShapeMode == "mixed":
            return "triangle" if genes[SHAPE_TYPE_GENE] < 0.5 else "rectangle"
        return self.ShapeMode

    # 図形1枚（モードにより三角形か長方形）を不透明度0.5で重ねる。名前は従来のまま
    def make_triangle(self, img_origin, genes):
        img_tmp = copy.deepcopy(img_origin)
        
        points = np.array([genes[0]*self.w_aim, genes[1]*self.h_aim, (genes[2]-0.5)*self.w_aim, (genes[3]-0.5)*self.h_aim, (genes[4]-0.5)*self.w_aim, (genes[5]-0.5)*self.h_aim])
        colors = np.array([genes[6]*256, genes[7]*256, genes[8]*256])
        colors = colors.astype(int)

        if self.shape_of(genes) == "rectangle":
            tmp = self.rectangle(img_tmp, points, colors)
        else:
            tmp = self.triangle(img_tmp, points, colors)
        img_tmp = 0.5*tmp + 0.5*img_tmp 
        img_tmp = img_tmp.astype(int)

        return img_tmp


    def triangle(self, img_tmp, points, colors):
        points = points.astype(int)
        tmp = copy.deepcopy(img_tmp)
        tmp = tmp.astype(np.uint8)
        pts = np.array([[points[0], points[1]], [points[0]+points[2], points[1]+points[3]], [points[0]+points[4], points[1]+points[5]]])
        cv2.fillConvexPoly(tmp, points=pts, color=(int(colors[0]), int(colors[1]), int(colors[2])))

        return tmp

    def rectangle(self, img_tmp, points, colors):
        """中心 (points[0], points[1])、半幅 |points[2]|、半高さ |points[3]| の軸に平行な長方形。"""
        tmp = copy.deepcopy(img_tmp).astype(np.uint8)
        x, y, half_w, half_h = points[0], points[1], abs(points[2]), abs(points[3])
        cv2.rectangle(tmp, (int(x - half_w), int(y - half_h)), (int(x + half_w), int(y + half_h)),
                      (int(colors[0]), int(colors[1]), int(colors[2])), -1)
        return tmp
    

    # genesデータや適応度などを外部ファイルに出力
    def Out_data(self, evaluated_data):
        path = os.path.join(self.OutDir, str(self.count+1), "diff")
        file_path = os.path.join(path, str(self.generation) + ".diff")
        if self.generation == 1:
            os.makedirs(path, exist_ok=True)
        # 適応度の出力（並び替え後）,csvと同じカンマ区切り
        with open(file_path, "w") as file:
            for item in evaluated_data:
                print(str(item[0][1]) +","+ str(item[0][0]), file=file)


    # 適応度の高い上位個体を保存
    def Save_elite(self, evaluated_data):
        elite_genes = list()
        evaluated_data = np.array(evaluated_data)
        # eliteの数だけ上から抽出
        g_set = np.array(self.genes_set)
        tmp_genes = list()
        for elite in range(self.EliteCount):
            tmp_genes = list()
            for i in range(self.ShapeNum):
                tmp_genes.append(g_set[i][int(evaluated_data[i][elite][1])].tolist())
            elite_genes.append(tmp_genes)
        return elite_genes


    # ---- 修正版の演算子（operators="improved"） ----
    def mutation_sigma(self):
        """ガウス摂動の標準偏差。探索の後半ほど小さくして微調整に移る。"""
        progress = min(self.generation / self.MaxGeneration, 1.0)
        return self.SigmaEnd + (self.SigmaStart - self.SigmaEnd) * (1 - progress)

    def gaussian_mutation(self, genes, sigma):
        """各次元を確率MutationRateでN(0, sigma)だけずらし、遺伝子の範囲[0,1)に収める。"""
        mask = np.random.random(genes.shape) < self.MutationRate
        genes = genes + mask * np.random.normal(0.0, sigma, genes.shape)
        return np.clip(genes, 0.0, np.nextafter(1.0, 0.0))

    def breed(self, evaluated_data):
        """各三角形の層ごとに、上位EliteCount個体から親を2つ選んで子を作る。

        evaluated_data[shape] は適応度順の [diff, 個体番号] のリスト。
        子の数は Population - EliteCount で、このあとエリート自身が加わる。
        """
        children = self.Population - self.EliteCount
        immigrants = int(children * self.ImmigrantRate)
        sigma = self.mutation_sigma()
        new_genes = list()
        for shape in range(self.ShapeNum):
            genes = np.asarray(self.genes_set[shape], dtype=np.float64)
            ranked = [int(item[1]) for item in evaluated_data[shape][:self.EliteCount]]
            first = genes[np.random.choice(ranked, children)]
            second = genes[np.random.choice(ranked, children)]
            child = np.where(np.random.random(first.shape) < self.CrossoverRate, second, first)
            child = self.gaussian_mutation(child, sigma)
            child[:immigrants] = np.random.random((immigrants, self.GenesDimension))
            new_genes.append(child.tolist())
        return new_genes

    def perturb_previous(self):
        """--use-prev の初期集団（前回の解の複製）を摂動する。先頭の1個体は前回の解のまま残す。"""
        sigma = self.mutation_sigma()
        for shape in range(self.ShapeNum):
            genes = np.asarray(self.genes_set[shape], dtype=np.float64)
            genes[1:] = self.gaussian_mutation(genes[1:], sigma)
            self.genes_set[shape] = genes.tolist()

    # ---- 授業配布版の演算子（operators="legacy"） ----
    def crossover(self, method):
        new_genes = list()
        for shape in range(self.ShapeNum):
            new_genes.append(list())
            for child in range(self.Population - self.EliteCount):
                new_genes[shape].append(self.genes_set[shape][child])

        if method==0:
            probability = (1 - (self.generation / self.MaxGeneration)**2)*0.5 
            for shape in range(self.ShapeNum):
                for child in range(self.Population - self.EliteCount):
                    for dim in range(self.GenesDimension):
                        Fate_random = random.uniform(0,1)
                        if Fate_random <= probability:
                            idx = int(self.Population*Fate_random**2)
                            new_genes[shape][child][dim] = self.genes_set[shape][idx][dim]
        return new_genes


    def mutation(self, Stagnation=-1):
        probability = (1 - (self.generation / self.MaxGeneration)**2)*0.5                          #突然変異をする確率
        if Stagnation == -1:
            serious_rate = self.Stagnation/(self.MaxGeneration - self.EliteCount)+0.2   # 停滞が大きくなれば突然変異する可能性も上げる
        else:
            serious_rate = Stagnation/(self.MaxGeneration - self.EliteCount)+0.2   # 停滞が大きくなれば突然変異する可能性も上げる
        serious_count = int(len(self.genes_set[0])*serious_rate)        # genes配列の大きさを掛けることで、配列のどこまでを突然変異与えるのか調整
        for shape in range(self.ShapeNum):
            for child in range(serious_count):
                for dim in range(self.GenesDimension):
                    Fate_random = random.uniform(0,1)      # 0~1の乱数を取得
                    if Fate_random <= probability:
                        self.genes_set[shape][child][dim] += random.random() # 0~1の乱数を付与
                        self.genes_set[shape][child][dim] %= 1 # 1未満の値を取得 


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="sample",
        description="三角形の重ね合わせで画像を近似するGA",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--name", default="Sample", help="出力先 Out/<name>/ の名前")
    parser.add_argument("--img", default="img/pearl_earring.jpg", help="目標画像のパス（相対パスはプロジェクトルート基準）")
    parser.add_argument("-g", "--max-generation", type=int, default=100, help="最大世代数")
    parser.add_argument("-p", "--population", type=int, default=50, help="1図形あたりの個体数")
    parser.add_argument("-e", "--elite-count", type=int, default=10, help="エリートとして残す個体数")
    parser.add_argument("-s", "--shape-num", type=int, default=100, help="重ねる三角形の数")
    parser.add_argument("--width", type=int, default=100, help="近似画像の幅")
    parser.add_argument("--height", type=int, default=100, help="近似画像の高さ")
    parser.add_argument("-l", "--loss", choices=OBJECTIVE_NAMES, default="rmse",
                        help="目的関数（rmse / mse / mae / lpips / hybrid: RMSE/255とLPIPSの混合）")
    parser.add_argument("--mix-lambda", type=float, default=0.5,
                        help="hybridのLPIPS重み。0: RMSE/255、1: LPIPS")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="LPIPSの実行デバイス")
    parser.add_argument("--lpips-net", choices=["alex", "vgg", "squeeze"], default="alex")
    parser.add_argument("--lpips-batch-size", type=int, default=50)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--operators", choices=OPERATOR_NAMES, default="improved",
                        help="交叉・突然変異（improved: 上位個体を親にしガウス摂動、legacy: 授業配布版のまま）")
    parser.add_argument("--shape-mode", choices=SHAPE_MODES, default="triangle",
                        help="図形（triangle: 三角形、rectangle: 軸平行の長方形、mixed: 遺伝子で三角形か長方形を選ぶ）")
    parser.add_argument("--use-prev", action="store_true", help="前回の結果（Out/<name>/）から再開する")
    parser.add_argument("--seed", type=int, help="乱数シード（指定すると同じ条件で再現可能）")
    parser.add_argument("--output-root", help="出力ルート（省略時は Out/）")
    args = parser.parse_args(argv)

    if min(args.max_generation, args.population, args.shape_num, args.width, args.height) <= 0:
        parser.error("世代数・個体数・三角形数・画像サイズは正の整数にしてください")
    if args.elite_count < 1:
        parser.error("--elite-count は1以上にしてください")
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error("--seed は0以上2**32未満にしてください")
    if args.lpips_batch_size < 1 or args.torch_threads < 1:
        parser.error("LPIPSのバッチサイズとスレッド数は正の整数にしてください")
    if not np.isfinite(args.mix_lambda) or not 0 <= args.mix_lambda <= 1:
        parser.error("--mix-lambda は0以上1以下の有限値にしてください")
    if args.loss in PERCEPTUAL_OBJECTIVES and min(args.width, args.height) < 64:
        parser.error("LPIPSでは画像の幅・高さを64以上にしてください")
    if args.elite_count >= args.population:
        parser.error("--elite-count は --population より小さくしてください")
    if args.elite_count >= args.max_generation:
        parser.error("--elite-count は --max-generation より小さくしてください")
    return args


def main(argv=None):
    args = parse_args(argv)
    # Setting=[Name, MaxGeneration, Population, EliteCount, GenesShapeDimension, GenesColorDimension, w_aim, h_aim, ImgPath, ShapeNum, UsePrev]
    # GenesShapeDimension(6)とGenesColorDimension(3)は make_triangle の実装に依存するので固定
    Setting = [args.name, args.max_generation, args.population, args.elite_count, 6, 3,
               args.width, args.height, args.img, args.shape_num, args.use_prev]
    output_root = os.path.join(ROOT_DIR, args.output_root) if args.output_root else None
    loss = create_loss(args.loss, device=args.device, net=args.lpips_net,
                       batch_size=args.lpips_batch_size, threads=args.torch_threads,
                       mix_lambda=args.mix_lambda) if args.loss in PERCEPTUAL_OBJECTIVES else args.loss
    triangle_ga = triangleGA(Setting, loss=loss, seed=args.seed, output_root=output_root,
                             operators=args.operators, shape_mode=args.shape_mode)
    triangle_ga.Start_GA()


if __name__ == "__main__":
    main()
