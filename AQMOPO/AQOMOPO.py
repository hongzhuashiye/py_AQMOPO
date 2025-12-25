import numpy as np
import math
import random
import copy
import matplotlib.pyplot as plt
from matplotlib import cm


# 假设所有之前定义的工具函数都已经导入或在上下文中定义
# 例如: GenerateReferencePoints, covFast, disInitial, measurementQ, 
# calWaterDirection, calCovMap, calPopulationValues, NormalizePopulation,
# NonDominatedSorting, makeTableQ, sumProbQ, levy, AssociateToReferencePoint,
# selectPopulation, Dominates, UpdateIdealPoint, PerformScalarizing

def AQMOPO(Plan, Block, Params):
    """
    自适应量子多目标路径规划优化算法 (AQMOPO) 主程序
    """

    # 1. 参数提取与初始化
    n_UUV = Plan['n_UUV']
    Initial = Plan['Initial']

    Zone_main = Block['Zone_main']
    ModCov = Block['ModCov']

    n_pop = Params['n_pop']
    gn_max = Params['gn_max']
    n_obj = Params['n_obj']
    n_division = Params['n_division']

    # 更新 Params
    Params['nPop'] = n_pop

    # 生成参考点 (NSGA-III 核心)
    # GenerateReferencePoints 返回 (M, N_points)
    Point_refer = GenerateReferencePoints(n_obj, n_division)
    Params['Zr'] = Point_refer
    Params['nZr'] = Point_refer.shape[1]

    # 初始化历史记录参数
    Params['zmin'] = np.array([])
    Params['zmax'] = np.array([])
    Params['smin'] = np.array([])

    # 定义个体模板 (Python 字典)
    individual_template = {
        'Ncoved': [], 'Centre': [], 'Link': [], 'Dis': [], 'DisInitial': [],
        'Task': [], 'TaskQ': [], 'Cov2Task': [], 'DirWater': [], 'CovMap': [],
        'Cost': [], 'NormalizedCost': [], 'DominationSet': [], 'DominatedCount': [],
        'Rank': [], 'AssociatedRef': [], 'DistanceToAssociatedRef': [], 'Index_old': 0
    }

    # 初始化记录结构
    Record = {
        'GN': [],
        'F1': {},  # 用字典存每一代的 F1
        'BestCost': np.full((n_obj, gn_max), np.inf),
        'St_P': {}  # 记录每一代的策略概率
    }

    print("Initializing Population...")

    # 2. 初始化种群 (Initialization)
    Pop = []
    for i in range(n_pop):
        ind = copy.deepcopy(individual_template)

        # 随机生成覆盖方案
        Map_Fast, Ncoved_Fast, Centre_Fast, Link_Fast, Dis_Fast = covFast(Zone_main, ModCov)

        ind['Index_old'] = i
        ind['Ncoved'] = Ncoved_Fast
        ind['Centre'] = Centre_Fast
        ind['Link'] = Link_Fast
        ind['Dis'] = Dis_Fast
        ind['DisInitial'] = disInitial(Initial, Centre_Fast)

        # 初始化量子概率矩阵 (均匀分布)
        n_centers = Centre_Fast.shape[0]
        ind['TaskQ'] = (1.0 / np.sqrt(n_UUV)) * np.ones((n_centers, n_UUV))

        # 测量与计算指标
        ind['Task'], ind['Cov2Task'] = measurementQ(ind['TaskQ'], ind['Centre'])
        ind['DirWater'] = calWaterDirection(ind, Block)
        ind['CovMap'] = calCovMap(ind, Block, Map_Fast)
        ind['Cost'] = calPopulationValues(ind, Plan, Block, Map_Fast)  # Cost 形状 (3, 1)

        Pop.append(ind)

    # 初始归一化与排序
    Pop, Params = NormalizePopulation(Pop, Params)
    Pop, F = NonDominatedSorting(Pop)

    # 提取第一前沿 (F1)
    # F[0] 存储的是索引列表
    F1 = [Pop[idx] for idx in F[0]]

    # 记录初始最佳成本 (沿 axis=1 找最小，假设 Cost 是 (3, 1))
    # 注意: F1 是一个列表，我们需要把所有 Cost 拼起来
    f1_costs = np.hstack([p['Cost'] for p in F1])  # (3, len(F1))
    CostBest_0 = np.min(f1_costs, axis=1)

    # 初始化策略选择概率 (4种策略，初始概率相等)
    # St_Q 用于轮盘赌选择
    St_Q = (1.0 / np.sqrt(4)) * np.ones((n_pop, 4))

    # 3. 主进化循环 (Main Loop)
    for gn in range(1, gn_max + 1):

        # 获取当前种群信息的概率表 (用于后续计算影响)
        TableQ_All = makeTableQ(Pop)
        TableQ_F1 = makeTableQ(F1)

        Record_St = np.zeros(n_pop, dtype=int)
        St_prob = St_Q ** 2  # 实际概率

        Pop_new = []

        # --- 生成新一代 (Offspring Generation) ---
        for i in range(n_pop):
            # 复制父代作为模板 (主要是为了继承 Centre 等基础结构)
            # 注意：原代码逻辑其实是重新 covFast 生成了新的地图结构？
            # 仔细看 MATLAB: [Map_Fast...] = covFast(...) 在循环外生成了一次吗？
            # 不，MATLAB 代码是在循环内: Pop_new = repmat... 然后 [Map_Fast...] = covFast
            # 等等，MATLAB 代码中 `Pop_new = repmat(Individual, 1)` 在循环外，
            # 但 `[Map_Fast...] = covFast` 是在 `for i=1:n_pop` 里面吗？
            # 仔细看您的输入代码： `Pop_new = repmat(Individual, 1); [Map_Fast...] = covFast...` 是在 for 循环外面！
            # 这意味着：**每一代，所有新个体都共用同一个新的随机 Map 结构（Centre, Link等）**。
            # 这是一个很特殊的逻辑，意味着这一代所有新个体都在解决同一个新的随机覆盖问题？
            # 或者说，这是为了让所有个体在同一个环境基准下竞争？
            # 让我们严格遵循 MATLAB 逻辑：在 gn 循环内，i 循环外，生成一次 covFast。

            # 修正：MATLAB 代码 `Pop_new = repmat` 在 i 循环外。
            # `[Map_Fast...] = covFast` 也在 i 循环外。
            pass

            # 严格对应 MATLAB 逻辑：在每一代开始时，生成一套新的覆盖拓扑
        Map_Fast, Ncoved_Fast, Centre_Fast, Link_Fast, Dis_Fast = covFast(Zone_main, ModCov)

        for i in range(n_pop):
            # 创建新个体
            new_ind = copy.deepcopy(individual_template)

            # 赋予新的拓扑结构
            new_ind['Ncoved'] = Ncoved_Fast
            new_ind['Centre'] = Centre_Fast
            new_ind['Link'] = Link_Fast
            new_ind['Dis'] = Dis_Fast
            new_ind['DisInitial'] = disInitial(Initial, Centre_Fast)
            new_ind['Index_old'] = i  # 记录父亲是谁

            # 准备 Q 表 (基于父代)
            TableQ_i = makeTableQ([Pop[i]])  # 父代 i 的信息

            # --- 策略选择 (Roulette Wheel) ---
            sumSt = 0
            randSt = random.random() * np.sum(St_prob[i, :])
            St = 3  # Default fallback (0-based: 3 corresponds to MATLAB 4)

            for nm in range(4):
                sumSt += St_prob[i, nm]
                if sumSt >= randSt:
                    St = nm  # 0, 1, 2, 3 (对应 MATLAB 1, 2, 3, 4)
                    break

            Record_St[i] = St  # 记录策略索引 (0-3)

            n_centers_new = Centre_Fast.shape[0]
            new_ind['TaskQ'] = np.zeros((n_centers_new, n_UUV))

            # --- 执行策略 ---
            # St = 0 (MATLAB 1): Levy + Global Best
            if St == 0:
                for nc in range(n_centers_new):
                    # 获取当前位置受不同群体影响的概率向量
                    coord = new_ind['Centre'][nc, :].reshape(1, 2)  # (1, 2)
                    P_i = sumProbQ(Block, coord, TableQ_i, n_UUV).flatten()
                    P_F1 = sumProbQ(Block, coord, TableQ_F1, n_UUV).flatten()
                    P_All = sumProbQ(Block, coord, TableQ_All, n_UUV).flatten()

                    # 进化公式
                    # rand(1, n_UUV)
                    rand_vec = np.random.rand(n_UUV)
                    levy_vec = levy(1, n_UUV, 1.8).flatten()

                    # P_selest = P_i + P_F1 .* levy + rand .* P_All * (decay)
                    term3 = rand_vec * P_All * (1 - gn / gn_max) ** (2 * gn / gn_max)
                    P_select = P_i + P_F1 * levy_vec + term3

                    # 边界处理与归一化
                    P_select = P_select * (P_select >= 0)
                    if np.sum(P_select) == 0: P_select = np.ones(n_UUV)
                    P_select = P_select / np.sum(P_select)

                    new_ind['TaskQ'][nc, :] = np.sqrt(P_select)

            # St = 1 (MATLAB 2): Levy + Random
            elif St == 1:
                for nc in range(n_centers_new):
                    coord = new_ind['Centre'][nc, :].reshape(1, 2)
                    P_i = sumProbQ(Block, coord, TableQ_i, n_UUV).flatten()
                    P_F1 = sumProbQ(Block, coord, TableQ_F1, n_UUV).flatten()

                    rand_vec = np.random.rand(n_UUV)
                    levy_vec = levy(1, n_UUV, 1.8).flatten()

                    # P_selest = P_i + P_F1 .* levy + rand
                    P_select = P_i + P_F1 * levy_vec + rand_vec

                    P_select = P_select * (P_select >= 0)
                    if np.sum(P_select) == 0: P_select = np.ones(n_UUV)
                    P_select = P_select / np.sum(P_select)

                    new_ind['TaskQ'][nc, :] = np.sqrt(P_select)

            # St = 2 (MATLAB 3): Mutation / Difference
            elif St == 2:
                alpha = np.random.rand(n_UUV) / 5.0
                H = random.random()

                for nc in range(n_centers_new):
                    coord = new_ind['Centre'][nc, :].reshape(1, 2)
                    P_i = sumProbQ(Block, coord, TableQ_i, n_UUV).flatten()
                    P_F1 = sumProbQ(Block, coord, TableQ_F1, n_UUV).flatten()
                    P_All = sumProbQ(Block, coord, TableQ_All, n_UUV).flatten()

                    if H < 0.5:
                        # P_selest = alpha .* decay .* (P_i - P_All)
                        P_select = alpha * (1 - gn / gn_max) * (P_i - P_All)
                    else:
                        # P_selest = alpha .* exp_decay
                        exp_decay = np.exp(-gn / (np.random.rand(n_UUV) * gn_max))
                        P_select = alpha * exp_decay

                    P_select = P_select * (P_select >= 0)
                    if np.sum(P_select) == 0: P_select = np.ones(n_UUV)
                    P_select = P_select / np.sum(P_select)

                    new_ind['TaskQ'][nc, :] = np.sqrt(P_select)

            # St = 3 (MATLAB 4): Rotation / Cosine
            else:
                sita = random.random() * np.pi
                for nc in range(n_centers_new):
                    coord = new_ind['Centre'][nc, :].reshape(1, 2)
                    P_i = sumProbQ(Block, coord, TableQ_i, n_UUV).flatten()
                    P_F1 = sumProbQ(Block, coord, TableQ_F1, n_UUV).flatten()

                    # P_selest = P_i + rand.*cos().*(P_F1 - P_i) - cos(sita)*decay*(P_i - P_F1)
                    term2 = np.random.rand(n_UUV) * np.cos((np.pi * gn) / (2 * gn_max)) * (P_F1 - P_i)
                    term3 = np.cos(sita) * (gn / gn_max) ** (2.0 / gn_max) * (P_i - P_F1)

                    P_select = P_i + term2 - term3

                    P_select = P_select * (P_select >= 0)
                    if np.sum(P_select) == 0: P_select = np.ones(n_UUV)
                    P_select = P_select / np.sum(P_select)

                    new_ind['TaskQ'][nc, :] = np.sqrt(P_select)

            # --- 计算各项指标 ---
            new_ind['Task'], new_ind['Cov2Task'] = measurementQ(new_ind['TaskQ'], new_ind['Centre'])
            new_ind['DirWater'] = calWaterDirection(new_ind, Block)
            new_ind['CovMap'] = calCovMap(new_ind, Block, Map_Fast)
            new_ind['Cost'] = calPopulationValues(new_ind, Plan, Block, Map_Fast)

            Pop_new.append(new_ind)

        # 记录策略概率历史
        Record['St_P'][gn] = St_prob.copy()

        # --- 更新策略概率 (Strategy Adaptation) ---
        for i in range(n_pop):
            num_W = Record_St[i]  # 当前使用的策略索引 (0-3)
            # 获取其他策略的索引
            Index_other = [idx for idx in range(4) if idx != num_W]

            Box = np.zeros(4)
            current_prob = St_prob[i, num_W]

            # 判断新个体是否支配老个体 (Pop_new[i] vs Pop[i])
            # 注意: Pop[i] 是父代，Pop_new[i] 是新生成的
            # 在这里，因为 Pop_new 是基于新的 Map 生成的，直接比较 Cost 是否公平？
            # 算法逻辑似乎接受这种随机性。

            if Dominates(Pop_new[i], Pop[i]):
                # 奖励机制
                if current_prob < 0.5:
                    dprob = 0.5 - current_prob
                    dprob_up = dprob * (gn / gn_max) ** (0.8 * (gn_max - gn) / gn_max) * random.random()

                    Box[num_W] = current_prob + dprob_up
                    dprob_other = dprob_up / 3.0
                    for other in Index_other:
                        Box[other] = St_prob[i, other] - dprob_other
                else:
                    dprob_up = 0.5 - current_prob  # 这里的逻辑有点怪，如果是 >0.5，dprob_up是负数？
                    # 照抄 MATLAB:
                    # dprob_up = 1/2 - St_prob(i, num_W); 
                    # Box(num_W) = St_prob(i, num_W) + dprob_up; -> 变成 0.5
                    # 这里可能意味着如果已经在高位，就稍微拉回 0.5 或者是笔误。
                    # 假设按照 MATLAB 逻辑直接翻译:
                    dprob_up = 0.5 - current_prob
                    Box[num_W] = current_prob + dprob_up
                    dprob_other = dprob_up / 3.0
                    for other in Index_other:
                        Box[other] = St_prob[i, other] - dprob_other
            else:
                # 惩罚机制
                if current_prob > 1.0 / 6.0:
                    dprob = current_prob - 1.0 / 6.0
                    dprob_up = dprob * (gn / gn_max) ** (0.8 * (gn_max - gn) / gn_max) * random.random()

                    Box[num_W] = current_prob - dprob_up
                    dprob_other = dprob_up / 3.0
                    for other in Index_other:
                        Box[other] = St_prob[i, other] + dprob_other
                else:
                    dprob_up = current_prob - 1.0 / 6.0
                    Box[num_W] = current_prob - dprob_up
                    dprob_other = dprob_up / 3.0
                    for other in Index_other:
                        Box[other] = St_prob[i, other] + dprob_other

            # 归一化 Box 确保和为 1
            # 加上一个极小值防止除零
            Box = Box * (Box > 0)
            if np.sum(Box) == 0: Box = np.ones(4)
            Box = Box / np.sum(Box)

            St_prob[i, :] = Box

        # 更新下一次迭代用的 St_Q (幅度)
        St_Q = np.sqrt(St_prob)

        # --- 环境选择 (Environmental Selection) ---
        # 合并种群
        Pop_box = Pop_new + F1  # 也就是 Pop_new 和上一代最好的 F1 竞争
        # 注意: 原代码是 [Pop_new, F1]。

        # NSGA-III 流程
        Pop_box, Params = NormalizePopulation(Pop_box, Params)
        Pop_box, F = NonDominatedSorting(Pop_box)
        Pop_box, d, rho = AssociateToReferencePoint(Pop_box, Params)
        Pop_selected = selectPopulation(Pop_box, F, d, rho, Params)

        Pop = Pop_selected

        # 重新整理新一代，为下一次循环做准备
        # 更新归一化和排序状态
        Pop, Params = NormalizePopulation(Pop, Params)
        Pop, F = NonDominatedSorting(Pop)
        F1 = [Pop[idx] for idx in F[0]]

        # 恢复 St_prob 信息
        # selectPopulation 可能会打乱顺序，所以依靠 Index_old 找回对应的策略概率
        # 注意: F1 中的个体可能来自上一代，也可能来自 Pop_new
        # 他们的 Index_old 都是 i。这可能会有冲突 (不同的个体有相同的 index_old)。
        # MATLAB 代码逻辑:
        # Box = St_prob; (这是基于循环初的 Pop 顺序的)
        # for i=1:n_pop ... num_old = Pop(i).Index_old ... St_prob(i,:) = Box(num_old,:)
        # 这里的 Index_old 是指它在“上一代 Pop”中的位置。
        # 如果个体来自 F1 (上一代的精英)，它的 Index_old 指向上一代的某位置。
        # 如果个体来自 Pop_new (这一代的新生)，它的 Index_old 指向它的父代位置。
        # 所以逻辑是通的：继承父辈/前身的策略概率。

        Box_prob = St_prob.copy()
        St_prob_new = np.zeros((n_pop, 4))
        for i in range(n_pop):
            num_old = Pop[i]['Index_old']
            # 防止索引越界 (安全检查)
            if num_old < n_pop:
                St_prob_new[i, :] = Box_prob[num_old, :]
            else:
                St_prob_new[i, :] = [0.25, 0.25, 0.25, 0.25]

            # 重置 Index_old 为当前位置，供下一代使用
            Pop[i]['Index_old'] = i

        St_prob = St_prob_new
        St_Q = np.sqrt(St_prob)

        # --- 记录数据 ---
        Record['GN'].append(gn)
        # 记录 F1 的任务分配表 (只存 Cov2Task 以节省内存)
        Record['F1'][gn] = [ind['Cov2Task'] for ind in F1]

        # 记录最佳成本
        # Cost 是 (3, 1), F1 是 list
        f1_costs = np.hstack([p['Cost'] for p in F1])  # (3, len(F1))
        cost_best_f1 = np.min(f1_costs, axis=1)  # (3,)

        for nobj_idx in range(n_obj):
            if gn == 1:
                prev_best = CostBest_0[nobj_idx]
            else:
                # 获取之前的历史最佳 (切片)
                prev_best = np.min(Record['BestCost'][nobj_idx, :gn - 1])

            current = cost_best_f1[nobj_idx]
            Record['BestCost'][nobj_idx, gn - 1] = min(current, prev_best)

        # --- 打印进度 ---
        print(f"Generation = {gn}")
        print("Best Cost = ", Record['BestCost'][:, gn - 1])

        # --- 可视化 (Visualization) ---
        if gn % 10 == 0 or gn == 1 or gn == gn_max:
            # 绘制 F1 中第一个解的任务划分
            # 这里简单调用 matplotlib 绘图
            plot_solution(F1[0], Block, n_UUV, gn)

    return Record


def plot_solution(solution, Block, n_UUV, gn):
    """
    可视化解的任务分配
    """
    plt.figure(figsize=(12, 8))
    plt.suptitle(f'Generation {gn} - Solution 0')

    rows = int(np.ceil(np.sqrt(n_UUV)))
    cols = int(np.ceil(n_UUV / rows))

    for i in range(n_UUV):
        ax = plt.subplot(rows, cols, i + 1)

        # 背景地图
        ax.imshow(Block['Zone'], cmap='gray', origin='lower')  # origin lower 对应 MATLAB 坐标系

        # 覆盖区域
        cov_map = solution['CovMap'][i]  # 0=Covered, 1=Empty (MATLAB logic)

        # 创建遮罩：覆盖区显示颜色，未覆盖区透明
        # CovMap 0 是覆盖区
        mask = (cov_map == 0)

        # 使用半透明颜色层
        # 创建一个全红/全蓝的图像
        color_layer = np.zeros((*cov_map.shape, 4))
        color_layer[mask, 0] = 1.0  # R
        color_layer[mask, 3] = 0.5  # Alpha

        ax.imshow(color_layer, origin='lower')

        # 绘制任务中心点
        task_indices = solution['Task'][i]
        if len(task_indices) > 0:
            centers = solution['Centre'][task_indices, :]
            # MATLAB plot(y, x) -> Python plot(y, x) provided Centre is [x, y]
            # 注意: imshow origin='lower' 时，x是列，y是行
            # Centre 存储通常是 [row, col] -> [y, x]
            ax.scatter(centers[:, 1], centers[:, 0], c='yellow', edgecolors='black', s=20)

            # 绘制水流方向
            direction = solution['DirWater'][i, :]
            center_mass = np.mean(centers, axis=0)
            ax.quiver(center_mass[1], center_mass[0], direction[1], direction[0], color='white', scale=5)

        # 绘制边界
        if 'Border_main' in Block and len(Block['Border_main']) > 0:
            bm = Block['Border_main']
            ax.plot(bm[:, 1], bm[:, 0], 'b-', linewidth=2)

        ax.set_title(f'UUV {i + 1}')
        ax.axis('off')

    plt.tight_layout()
    plt.show()