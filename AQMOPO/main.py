import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import random
import copy
import math
from scipy.special import gamma
import sys


# ==============================================================================
# 第一部分：所有基础工具函数 (Tools)
# ==============================================================================

def covFast(Zone_main, ModCov):
    """快速随机覆盖生成算法"""
    rows, cols = Zone_main.shape
    Box = 1 - Zone_main
    Zone_Fast = [[[] for _ in range(cols)] for _ in range(rows)]
    Map_Fast = []
    Ncoved_Fast = np.zeros((rows, cols))
    Centre_Fast = []
    Link_Fast_List = []
    num_block = 0

    while np.any(Box > 0):
        current_map_fast = np.zeros((rows, cols))
        points_s = np.argwhere(Box > 0)
        idx = random.randint(0, len(points_s) - 1)
        sx, sy = points_s[idx]
        Centre_Fast.append([sx, sy])

        for row in Link_Fast_List:
            row.append(0)
        new_row = [0] * (num_block + 1)
        Link_Fast_List.append(new_row)

        R_mod = len(ModCov)
        C_mod = len(ModCov[0]) if R_mod > 0 else 0

        for i in range(R_mod):
            for j in range(C_mod):
                offset = ModCov[i][j]
                if offset is not None and len(offset) > 0:
                    dx = sx + offset[0]
                    dy = sy + offset[1]
                    if 0 <= dx < rows and 0 <= dy < cols:
                        if Zone_main[dx, dy] == 0:
                            current_map_fast[dx, dy] = 1
                            Zone_Fast[dx][dy].append(num_block)
                            Box[dx, dy] = 0
                            if len(Zone_Fast[dx][dy]) > 1:
                                for ic in range(len(Zone_Fast[dx][dy]) - 1):
                                    prev_block_idx = Zone_Fast[dx][dy][ic]
                                    Link_Fast_List[num_block][prev_block_idx] = 1
                                    Link_Fast_List[prev_block_idx][num_block] = 1
                            Ncoved_Fast[dx, dy] = len(Zone_Fast[dx][dy])
        Map_Fast.append(current_map_fast)
        num_block += 1

    n_blocks = num_block
    Centre_Fast = np.array(Centre_Fast)
    Link_Fast = np.array(Link_Fast_List)
    Dis_Fast = np.full((n_blocks, n_blocks), np.inf)
    for i in range(n_blocks):
        for j in range(i, n_blocks):
            dist = np.sqrt((Centre_Fast[i, 0] - Centre_Fast[j, 0]) ** 2 +
                           (Centre_Fast[i, 1] - Centre_Fast[j, 1]) ** 2)
            Dis_Fast[i, j] = dist
            Dis_Fast[j, i] = dist

    return Map_Fast, Ncoved_Fast, Centre_Fast, Link_Fast, Dis_Fast


def disInitial(Initial, Centre_Fast):
    """计算初始距离"""
    Initial = np.array(Initial)
    Centre_Fast = np.array(Centre_Fast)
    diff = Initial - Centre_Fast
    D = np.linalg.norm(diff, axis=1)
    return D


def levy(n, m, beta):
    """生成 Levy 飞行步长"""
    num = gamma(1 + beta) * np.sin(np.pi * beta / 2)
    den = gamma((1 + beta) / 2) * beta * (2 ** ((beta - 1) / 2))
    sigma_u = (num / den) ** (1 / beta)
    u = np.random.normal(0, sigma_u, (n, m))
    v = np.random.normal(0, 1, (n, m))
    z = u / (np.abs(v) ** (1 / beta))
    return z


def calWaterDirection(Chromo, Block):
    """计算水流方向"""
    n_UUV = len(Chromo['Task'])
    ModCov = Block['ModCov']
    R_mod = len(ModCov) / 2.0
    V_water = [[] for _ in range(n_UUV)]
    water_coords = Block['Water']['coordinate']
    water_V = Block['Water']['V']
    Zone_main = Block['Zone_main']
    rows = len(water_coords)
    cols = len(water_coords[0]) if rows > 0 else 0
    Centres = np.array(Chromo['Centre'])

    for iw in range(rows):
        for jw in range(cols):
            coord = water_coords[iw][jw]
            if coord is None: continue
            wx, wy = coord[0], coord[1]
            if 0 <= wx < Zone_main.shape[0] and 0 <= wy < Zone_main.shape[1]:
                if Zone_main[wx, wy] == 0:
                    for i in range(n_UUV):
                        found_assignment = False
                        task_indices = Chromo['Task'][i]
                        for n_select in task_indices:
                            sx = Centres[n_select, 0]
                            sy = Centres[n_select, 1]
                            dist_sq = (wx - sx) ** 2 + (wy - sy) ** 2
                            if dist_sq <= R_mod ** 2:
                                v_vec = water_V[iw][jw]
                                V_water[i].append(v_vec)
                                found_assignment = True
                                break
                        if found_assignment: break

    V_mean = np.zeros((n_UUV, 2))
    for i in range(n_UUV):
        data = np.array(V_water[i])
        if len(data) > 0:
            def sum_clean(arr):
                if len(arr) < 3: return np.sum(arr)
                q1 = np.percentile(arr, 25)
                q3 = np.percentile(arr, 75)
                iqr = q3 - q1
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
                clean_data = arr[(arr >= lower) & (arr <= upper)]
                return np.sum(clean_data)

            sum_x = sum_clean(data[:, 0])
            sum_y = sum_clean(data[:, 1])
            count = len(data)
            V_mean[i, 0] = sum_x / count
            V_mean[i, 1] = sum_y / count

    Dir_water = np.zeros((n_UUV, 2))
    for i in range(n_UUV):
        vx, vy = V_mean[i, 0], V_mean[i, 1]
        norm = np.sqrt(vx ** 2 + vy ** 2)
        if norm > 1e-6:
            Dir_water[i, 0] = vx / norm
            Dir_water[i, 1] = vy / norm
    return Dir_water


def calCovMap(Chromo, Block, Map_Fast):
    """生成覆盖地图"""
    n_UUV = len(Chromo['Task'])
    map_shape = Block['Zone'].shape
    CovMap = []
    for i in range(n_UUV):
        Box = np.zeros(map_shape)
        task_indices = Chromo['Task'][i]
        for n_select in task_indices:
            if n_select < len(Map_Fast):
                Box = Box + Map_Fast[n_select]
        Box = (Box > 0).astype(int)
        cov_map_i = 1 - Box
        CovMap.append(cov_map_i)
    return CovMap


def disCal(D):
    """TSP 贪婪路径计算"""
    n_cov = D.shape[0]
    if n_cov <= 1: return 0
    gn = n_cov - 1
    dis = 0
    unvisited_mask = np.ones(n_cov, dtype=bool)
    unvisited_mask[0] = False
    current_node = 0
    for i in range(gn):
        unvisited_indices = np.where(unvisited_mask)[0]
        if len(unvisited_indices) == 0: break
        dists = D[current_node, unvisited_indices]
        min_idx = np.argmin(dists)
        dis_min = dists[min_idx]
        next_node = unvisited_indices[min_idx]
        dis += dis_min
        unvisited_mask[next_node] = False
        current_node = next_node
    return dis


def calPopulationValues(Chromo, Plan, Block, Map_Fast):
    """计算目标函数 Cost"""
    n_UUV = len(Chromo['Task'])
    ModCov = Block['ModCov']
    R_mod = len(ModCov) / 2.0
    v_UUV = Plan['v_UUV']
    p_task = Plan['p_task']

    # 1. Distance
    dis_task = np.zeros(n_UUV)
    for i in range(n_UUV):
        index_dis = Chromo['Task'][i]
        if len(index_dis) > 1:
            box_initial = Chromo['DisInitial'][index_dis]
            box_dis = Chromo['Dis'][np.ix_(index_dis, index_dis)]
            path_len = disCal(box_dis)
            dis_task[i] = path_len + np.min(box_initial) * 2
        elif len(index_dis) == 1:
            dis_task[i] = Chromo['DisInitial'][index_dis[0]] * 2
    zone_len = len(Block['Zone'])
    dis_all = 2 * (Block['nPoint_main'] / (np.pi * R_mod ** 2)) * zone_len
    if dis_all == 0: dis_all = 1
    value_dis = np.sum(dis_task) / dis_all

    # 2. Equilibrium
    T_sum = np.zeros(n_UUV)
    for i in range(n_UUV):
        t_move = dis_task[i] / v_UUV
        index_dis = Chromo['Task'][i]
        box_accum = np.zeros(Block['Zone'].shape)
        for n_select in index_dis:
            if n_select < len(Map_Fast):
                box_accum = box_accum + Map_Fast[n_select]
        s_task = np.sum(box_accum > 0)
        t_task = s_task / p_task
        T_sum[i] = t_move + t_task
    t_mean = np.mean(T_sum)
    t_std = np.std(T_sum, ddof=1)
    value_equil = (t_std / t_mean) if t_mean > 0 else 0
    value_equil = (value_equil ** 0.1) / 2.0

    # 3. Rules / Turning
    Dir_water = Chromo['DirWater']
    bm = Block['Border_main']
    xmin = max(0, int(np.min(bm[:, 0])) - 1)
    ymin = max(0, int(np.min(bm[:, 1])) - 1)
    rows, cols = Block['Zone'].shape
    xmax = min(int(np.max(bm[:, 0])), rows - 1)
    ymax = min(int(np.max(bm[:, 1])), cols - 1)
    n_turn = np.zeros(n_UUV)

    for i in range(n_UUV):
        cov_map = Chromo['CovMap'][i]
        sx = np.sign(Dir_water[i, 0])
        sy = np.sign(Dir_water[i, 1])
        dd = 4 * Plan['R']

        if sx == 0:  # Scan Y
            dn = 0
            x = xmin + dd / 2
            while x <= xmax:
                flag = 0
                ix = int(round(x))
                if 0 <= ix < rows:
                    for y in range(ymin, ymax + 1):
                        val = cov_map[ix, y]
                        if flag == 0 and val == 0:
                            flag = 1; n_turn[i] += 1
                        elif flag == 1 and val == 1:
                            flag = 0; n_turn[i] += 1
                        elif flag == 1 and val == 0 and y == ymax:
                            flag = 0; n_turn[i] += 1
                dn += 1;
                x = xmin + dd / 2 + dn * dd
        elif sy == 0 and sx != 0:  # Scan X
            dn = 0
            y = ymin + dd / 2
            while y <= ymax:
                flag = 0
                iy = int(round(y))
                if 0 <= iy < cols:
                    for x in range(xmin, xmax + 1):
                        val = cov_map[x, iy]
                        if flag == 0 and val == 0:
                            flag = 1; n_turn[i] += 1
                        elif flag == 1 and val == 1:
                            flag = 0; n_turn[i] += 1
                        elif flag == 1 and val == 0 and x == xmax:
                            flag = 0; n_turn[i] += 1
                dn += 1;
                y = ymin + dd / 2 + dn * dd

    nturn_denom = (Block['nPoint_main'] / (np.pi * (R_mod / 2) ** 2)) * R_mod / Plan['R']
    nturn_denom = round(nturn_denom)
    if nturn_denom == 0: nturn_denom = 1
    value_rule = np.sum(n_turn) / nturn_denom

    return np.array([[value_dis], [value_equil], [value_rule]])


def Dominates(x, y):
    """Pareto 支配判断"""
    if isinstance(x, dict) and 'Cost' in x:
        val_x = np.array(x['Cost']).flatten()
    else:
        val_x = np.array(x).flatten()
    if isinstance(y, dict) and 'Cost' in y:
        val_y = np.array(y['Cost']).flatten()
    else:
        val_y = np.array(y).flatten()
    return np.all(val_x <= val_y) and np.any(val_x < val_y)


def NonDominatedSorting(Pop):
    """非支配排序"""
    n_pop = len(Pop)
    for i in range(n_pop):
        Pop[i]['DominationSet'] = []
        Pop[i]['DominatedCount'] = 0
    F = [[]]
    for i in range(n_pop):
        for j in range(i + 1, n_pop):
            p, q = Pop[i], Pop[j]
            if Dominates(p, q):
                p['DominationSet'].append(j);
                q['DominatedCount'] += 1
            elif Dominates(q, p):
                q['DominationSet'].append(i);
                p['DominatedCount'] += 1
        if Pop[i]['DominatedCount'] == 0:
            Pop[i]['Rank'] = 1;
            F[0].append(i)
    k = 0
    while True:
        Q = []
        for i in F[k]:
            p = Pop[i]
            for j in p['DominationSet']:
                q = Pop[j]
                q['DominatedCount'] -= 1
                if q['DominatedCount'] == 0:
                    q['Rank'] = k + 2;
                    Q.append(j)
        if len(Q) == 0: break
        F.append(Q);
        k += 1
    return Pop, F


def GetFixedRowSumIntegerMatrix(M, RowSum):
    """参考点生成辅助递归"""
    if M < 1: raise ValueError
    if M == 1: return np.array([[RowSum]])
    A_list = []
    for i in range(RowSum + 1):
        B = GetFixedRowSumIntegerMatrix(M - 1, RowSum - i)
        current_col = np.full((B.shape[0], 1), i)
        A_list.append(np.hstack((current_col, B)))
    return np.vstack(A_list) if A_list else np.empty((0, M))


def GenerateReferencePoints(M, p):
    """生成参考点"""
    return GetFixedRowSumIntegerMatrix(M, p).T / p


def UpdateIdealPoint(Pop, zmin_prev=None):
    """更新理想点"""
    if not Pop: return zmin_prev
    current_costs = np.array([ind['Cost'] for ind in Pop])
    if current_costs.ndim == 3: current_costs = np.squeeze(current_costs)
    if current_costs.ndim == 1: current_costs = current_costs.reshape(1, -1)
    current_min = np.min(current_costs, axis=0)
    if zmin_prev is None or len(zmin_prev) == 0: return current_min
    return np.minimum(np.array(zmin_prev).flatten(), current_min.flatten())


def GetScalarizingVector(nObj, j):
    vec = np.full(nObj, 1e-10);
    vec[j] = 1.0;
    return vec


def PerformScalarizing(z, Params):
    """标量化寻找极值点"""
    # z 的形状必须是 (n_obj, n_pop)
    n_obj, n_pop = z.shape
    if 'smin' in Params and Params['smin'] is not None and len(Params['smin']) > 0:
        zmax = Params['zmax'].copy();
        smin = Params['smin'].copy()
    else:
        zmax = np.zeros((n_obj, n_obj));
        smin = np.full(n_obj, np.inf)
    for j in range(n_obj):
        w_col = GetScalarizingVector(n_obj, j).reshape(-1, 1)
        s = np.max(z / w_col, axis=0)
        ind = np.argmin(s);
        sminj = s[ind]
        if sminj < smin[j]:
            smin[j] = sminj;
            zmax[:, j] = z[:, ind]
    Params['zmax'] = zmax;
    Params['smin'] = smin
    return Params


def FindHyperplaneIntercepts(zmax):
    """计算截距"""
    M = zmax.shape[0]
    try:
        x, _, _, _ = np.linalg.lstsq(zmax.T, np.ones(M), rcond=None)
        w = x;
        w[np.abs(w) < 1e-9] = 1e-9;
        a = 1.0 / w
    except:
        a = np.max(zmax, axis=1)
    return a.reshape(-1, 1)


def NormalizePopulation(Pop, Params):
    """种群归一化 (修复了 3D 数组错误)"""
    Params['zmin'] = UpdateIdealPoint(Pop, Params.get('zmin'))

    # 【关键修复】: 处理 np.array 产生的多余维度
    raw_costs = np.array([ind['Cost'] for ind in Pop])  # (N, M, 1) or (N, M)
    if raw_costs.ndim == 3:
        raw_costs = raw_costs.squeeze()  # 变成 (N, M)

    costs = raw_costs.T  # 变成 (M, N)

    zmin_vec = Params['zmin'].flatten().reshape(-1, 1)
    fp = costs - zmin_vec

    Params = PerformScalarizing(fp, Params)
    a = FindHyperplaneIntercepts(Params['zmax'])
    a_vec = a.flatten().reshape(-1, 1);
    a_vec[np.abs(a_vec) < 1e-6] = 1e-6
    normalized_fp = fp / a_vec
    for i in range(len(Pop)): Pop[i]['NormalizedCost'] = normalized_fp[:, i]
    return Pop, Params


def AssociateToReferencePoint(Pop, Params):
    """参考点关联"""
    Zr = Params['Zr'];
    nZr = Zr.shape[1];
    n_pop = len(Pop)
    rho = np.zeros(nZr, dtype=int);
    d = np.zeros((n_pop, nZr))
    for i in range(n_pop):
        z = np.array(Pop[i]['NormalizedCost']).flatten()
        for j in range(nZr):
            ref = Zr[:, j];
            w = ref / np.linalg.norm(ref)
            d[i, j] = np.linalg.norm(z - np.dot(w, z) * w)
        jmin = np.argmin(d[i, :]);
        dmin = d[i, jmin]
        Pop[i]['AssociatedRef'] = jmin;
        Pop[i]['DistanceToAssociatedRef'] = dmin
        rho[jmin] += 1
    return Pop, d, rho


def selectPopulation(Pop, F, d, rho, Params):
    """环境选择"""
    n_pop = Params['nPop']
    if len(Pop) == n_pop: return Pop
    newpop = [];
    last_front_indices = []
    for i in range(len(F)):
        front = F[i]
        if len(newpop) + len(front) <= n_pop:
            for ind in front: newpop.append(Pop[ind])
        else:
            last_front_indices = list(front);
            break
    if len(newpop) >= n_pop: return newpop
    rho_local = rho.copy().astype(float)
    while True:
        j_min = np.argmin(rho_local)
        candidates = [ind for ind in last_front_indices if Pop[ind]['AssociatedRef'] == j_min]
        if not candidates: rho_local[j_min] = np.inf; continue
        if rho_local[j_min] == 0:
            idx = np.argmin(d[candidates, j_min]);
            member = candidates[idx]
        else:
            member = random.choice(candidates)
        newpop.append(Pop[member]);
        last_front_indices.remove(member);
        rho_local[j_min] += 1
        if len(newpop) >= n_pop: break
    return newpop


def makeTableQ(Pop):
    """构建 Q 表"""
    Table = []
    for i in range(len(Pop)):
        tasks = Pop[i]['Task'];
        centre = Pop[i]['Centre'];
        task_q = Pop[i]['TaskQ']
        for j in range(len(tasks)):
            for num in tasks[j]:
                Table.append([centre[num, :], task_q[num, :]])
    return Table


def sumProbQ(Block, Centre, Table, n_bit):
    """计算概率"""
    n_c = len(Centre);
    r = Block['R_cov']
    P = np.zeros((n_c, n_bit))
    for i in range(n_c):
        cx, cy = Centre[i, 0], Centre[i, 1]
        P_box = np.zeros(n_bit);
        n_sum = 0
        for j in range(len(Table)):
            tx, ty = Table[j][0][0], Table[j][0][1]
            dL = np.sqrt((cx - tx) ** 2 + (cy - ty) ** 2)
            if dL < 2 * r - 1e-9:
                theta = 2 * np.arccos((dL / 2.0) / r)
                area = 2 * (theta * r ** 2 / 2.0 - dL ** 2 * np.tan(theta / 2.0) / 4.0)
                if area > 0:
                    P_pop = Table[j][1] ** 2
                    P_box += P_pop * (area / ((2 * np.pi * r) ** 2))
                    n_sum += 1
        if n_sum == 0:
            P_box = np.ones(n_bit) / n_bit
        else:
            total = np.sum(P_box)
            if total > 0:
                P_box /= total
            else:
                P_box = np.ones(n_bit) / n_bit
        P[i, :] = P_box
    return P


def measurementQ(Q, Centre):
    """测量坍缩"""
    N_Q, N_bit = Q.shape
    Task = [[] for _ in range(N_bit)]
    for i in range(N_Q):
        Box = Q[i, :] ** 2;
        dp = np.sum(Box)
        n2Bit = -1;
        sumP = 0;
        randNum = random.random() * dp
        for rn in range(N_bit):
            sumP += Box[rn]
            if sumP >= randNum: n2Bit = rn; break
        if n2Bit == -1: n2Bit = N_bit - 1
        Task[n2Bit].append(i)
    Cov2Task_list = []
    for j in range(N_bit):
        for num in Task[j]:
            Cov2Task_list.append([Centre[num, 0], Centre[num, 1], j])
    Cov2Task = np.array(Cov2Task_list) if Cov2Task_list else np.empty((0, 3))
    return Task, Cov2Task


# ==============================================================================
# 第二部分：可视化函数
# ==============================================================================

def plot_solution(solution, Block, n_UUV, gn):
    """可视化解"""
    plt.figure(figsize=(12, 8))
    plt.suptitle(f'Generation {gn} - Solution 0 (Pareto Front)')
    rows = int(np.ceil(np.sqrt(n_UUV)))
    cols = int(np.ceil(n_UUV / rows))

    for i in range(n_UUV):
        ax = plt.subplot(rows, cols, i + 1)
        ax.imshow(Block['Zone'], cmap='gray', origin='lower')

        cov_map = solution['CovMap'][i]
        mask = (cov_map == 0)
        color_layer = np.zeros((*cov_map.shape, 4))
        color_layer[mask, 0] = 1.0;
        color_layer[mask, 3] = 0.5
        ax.imshow(color_layer, origin='lower')

        task_indices = solution['Task'][i]
        if len(task_indices) > 0:
            centers = solution['Centre'][task_indices, :]
            ax.scatter(centers[:, 1], centers[:, 0], c='yellow', edgecolors='black', s=20)

            d = solution['DirWater'][i, :]
            cm = np.mean(centers, axis=0)
            ax.quiver(cm[1], cm[0], d[1], d[0], color='white', scale=5)

        if 'Border_main' in Block and len(Block['Border_main']) > 0:
            bm = Block['Border_main']
            ax.plot(bm[:, 1], bm[:, 0], 'b-', linewidth=2)
        ax.set_title(f'UUV {i + 1}');
        ax.axis('off')
    plt.tight_layout()
    plt.show()


# ==============================================================================
# 第三部分：AQMOPO 主逻辑
# ==============================================================================

def AQMOPO(Plan, Block, Params):
    """AQMOPO 主程序"""
    n_UUV = Plan['n_UUV'];
    Initial = Plan['Initial']
    Zone_main = Block['Zone_main'];
    ModCov = Block['ModCov']
    n_pop = Params['n_pop'];
    gn_max = Params['gn_max']
    n_obj = Params['n_obj'];
    n_division = Params['n_division']

    Params['nPop'] = n_pop
    Point_refer = GenerateReferencePoints(n_obj, n_division)
    Params['Zr'] = Point_refer;
    Params['nZr'] = Point_refer.shape[1]
    Params['zmin'] = [];
    Params['zmax'] = [];
    Params['smin'] = []

    individual_template = {
        'Ncoved': [], 'Centre': [], 'Link': [], 'Dis': [], 'DisInitial': [],
        'Task': [], 'TaskQ': [], 'Cov2Task': [], 'DirWater': [], 'CovMap': [],
        'Cost': [], 'NormalizedCost': [], 'DominationSet': [], 'DominatedCount': [],
        'Rank': [], 'AssociatedRef': [], 'DistanceToAssociatedRef': [], 'Index_old': 0
    }
    Record = {'GN': [], 'F1': {}, 'BestCost': np.full((n_obj, gn_max), np.inf), 'St_P': {}}

    print("Initializing Population...")
    Pop = []
    for i in range(n_pop):
        ind = copy.deepcopy(individual_template)
        Map_Fast, Ncoved_Fast, Centre_Fast, Link_Fast, Dis_Fast = covFast(Zone_main, ModCov)
        ind['Index_old'] = i;
        ind['Ncoved'] = Ncoved_Fast;
        ind['Centre'] = Centre_Fast
        ind['Link'] = Link_Fast;
        ind['Dis'] = Dis_Fast;
        ind['DisInitial'] = disInitial(Initial, Centre_Fast)
        n_centers = Centre_Fast.shape[0]
        ind['TaskQ'] = (1.0 / np.sqrt(n_UUV)) * np.ones((n_centers, n_UUV))
        ind['Task'], ind['Cov2Task'] = measurementQ(ind['TaskQ'], ind['Centre'])
        ind['DirWater'] = calWaterDirection(ind, Block)
        ind['CovMap'] = calCovMap(ind, Block, Map_Fast)
        ind['Cost'] = calPopulationValues(ind, Plan, Block, Map_Fast)
        Pop.append(ind)

    Pop, Params = NormalizePopulation(Pop, Params)
    Pop, F = NonDominatedSorting(Pop)
    F1 = [Pop[idx] for idx in F[0]]
    f1_costs = np.hstack([p['Cost'] for p in F1])
    CostBest_0 = np.min(f1_costs, axis=1)
    St_Q = (1.0 / np.sqrt(4)) * np.ones((n_pop, 4))

    for gn in range(1, gn_max + 1):
        TableQ_All = makeTableQ(Pop);
        TableQ_F1 = makeTableQ(F1)
        Record_St = np.zeros(n_pop, dtype=int);
        St_prob = St_Q ** 2
        Pop_new = []
        Map_Fast, Ncoved_Fast, Centre_Fast, Link_Fast, Dis_Fast = covFast(Zone_main, ModCov)

        for i in range(n_pop):
            new_ind = copy.deepcopy(individual_template)
            new_ind['Ncoved'] = Ncoved_Fast;
            new_ind['Centre'] = Centre_Fast
            new_ind['Link'] = Link_Fast;
            new_ind['Dis'] = Dis_Fast
            new_ind['DisInitial'] = disInitial(Initial, Centre_Fast);
            new_ind['Index_old'] = i

            TableQ_i = makeTableQ([Pop[i]])
            sumSt = 0;
            randSt = random.random() * np.sum(St_prob[i, :]);
            St = 3
            for nm in range(4):
                sumSt += St_prob[i, nm]
                if sumSt >= randSt: St = nm; break
            Record_St[i] = St

            n_c = Centre_Fast.shape[0];
            new_ind['TaskQ'] = np.zeros((n_c, n_UUV))

            for nc in range(n_c):
                coord = new_ind['Centre'][nc, :].reshape(1, 2)
                P_i = sumProbQ(Block, coord, TableQ_i, n_UUV).flatten()
                P_F1 = sumProbQ(Block, coord, TableQ_F1, n_UUV).flatten()
                P_All = sumProbQ(Block, coord, TableQ_All, n_UUV).flatten()

                if St == 0:
                    term3 = np.random.rand(n_UUV) * P_All * (1 - gn / gn_max) ** (2 * gn / gn_max)
                    P_sel = P_i + P_F1 * levy(1, n_UUV, 1.8).flatten() + term3
                elif St == 1:
                    P_sel = P_i + P_F1 * levy(1, n_UUV, 1.8).flatten() + np.random.rand(n_UUV)
                elif St == 2:
                    H = random.random();
                    alpha = np.random.rand(n_UUV) / 5.0
                    if H < 0.5:
                        P_sel = alpha * (1 - gn / gn_max) * (P_i - P_All)
                    else:
                        P_sel = alpha * np.exp(-gn / (np.random.rand(n_UUV) * gn_max))
                else:
                    sita = random.random() * np.pi
                    term2 = np.random.rand(n_UUV) * np.cos((np.pi * gn) / (2 * gn_max)) * (P_F1 - P_i)
                    term3 = np.cos(sita) * (gn / gn_max) ** (2.0 / gn_max) * (P_i - P_F1)
                    P_sel = P_i + term2 - term3

                P_sel = P_sel * (P_sel >= 0)
                if np.sum(P_sel) == 0: P_sel = np.ones(n_UUV)
                new_ind['TaskQ'][nc, :] = np.sqrt(P_sel / np.sum(P_sel))

            new_ind['Task'], new_ind['Cov2Task'] = measurementQ(new_ind['TaskQ'], new_ind['Centre'])
            new_ind['DirWater'] = calWaterDirection(new_ind, Block)
            new_ind['CovMap'] = calCovMap(new_ind, Block, Map_Fast)
            new_ind['Cost'] = calPopulationValues(new_ind, Plan, Block, Map_Fast)
            Pop_new.append(new_ind)

        Record['St_P'][gn] = St_prob.copy()

        for i in range(n_pop):
            num_W = Record_St[i];
            idx_o = [x for x in range(4) if x != num_W]
            Box = np.zeros(4);
            cp = St_prob[i, num_W]
            if Dominates(Pop_new[i], Pop[i]):
                dup = (0.5 - cp) * (gn / gn_max) ** (
                            0.8 * (gn_max - gn) / gn_max) * random.random() if cp < 0.5 else 0.5 - cp
                Box[num_W] = cp + dup;
                doth = dup / 3.0
                for o in idx_o: Box[o] = St_prob[i, o] - doth
            else:
                dup = (cp - 1.0 / 6.0) * (gn / gn_max) ** (
                            0.8 * (gn_max - gn) / gn_max) * random.random() if cp > 1 / 6 else cp - 1 / 6
                Box[num_W] = cp - dup;
                doth = dup / 3.0
                for o in idx_o: Box[o] = St_prob[i, o] + doth
            Box = Box * (Box > 0);
            if np.sum(Box) == 0: Box = np.ones(4)
            St_prob[i, :] = Box / np.sum(Box)
        St_Q = np.sqrt(St_prob)

        Pop_box = Pop_new + F1
        Pop_box, Params = NormalizePopulation(Pop_box, Params)
        Pop_box, F = NonDominatedSorting(Pop_box)
        Pop_box, d, rho = AssociateToReferencePoint(Pop_box, Params)
        Pop = selectPopulation(Pop_box, F, d, rho, Params)

        Pop, Params = NormalizePopulation(Pop, Params)
        Pop, F = NonDominatedSorting(Pop)
        F1 = [Pop[idx] for idx in F[0]]

        Box_prob = St_prob.copy();
        St_prob_new = np.zeros((n_pop, 4))
        for i in range(n_pop):
            no = Pop[i]['Index_old']
            St_prob_new[i, :] = Box_prob[no, :] if no < n_pop else 0.25
            Pop[i]['Index_old'] = i
        St_prob = St_prob_new;
        St_Q = np.sqrt(St_prob)

        Record['GN'].append(gn)
        Record['F1'][gn] = [ind['Cov2Task'] for ind in F1]
        f1_c = np.hstack([p['Cost'] for p in F1]);
        c_best = np.min(f1_c, axis=1)
        for nobj in range(n_obj):
            pb = CostBest_0[nobj] if gn == 1 else np.min(Record['BestCost'][nobj, :gn - 1])
            Record['BestCost'][nobj, gn - 1] = min(c_best[nobj], pb)

        print(f"Generation = {gn}, Best Cost = {Record['BestCost'][:, gn - 1]}")

        if gn % 10 == 0 or gn == 1 or gn == gn_max:
            plot_solution(F1[0], Block, n_UUV, gn)

    return Record


# ==============================================================================
# 第四部分：数据转换与启动 (Main Execution)
# ==============================================================================

def mat_obj_to_dict(mat_obj):
    """鲁棒的 mat 转 dict 工具"""
    if isinstance(mat_obj, sio.matlab.mio5_params.mat_struct):
        return {name: mat_obj_to_dict(mat_obj.__dict__[name]) for name in mat_obj._fieldnames}
    elif isinstance(mat_obj, np.ndarray):
        if mat_obj.dtype == 'object' and not isinstance(mat_obj, (str, bytes)):
            data = [mat_obj_to_dict(elem) for elem in mat_obj]
            try:
                return np.array(data)
            except ValueError:
                return data
        else:
            return mat_obj
    else:
        return mat_obj


if __name__ == "__main__":
    print("正在加载 MATLAB 数据文件...")
    try:
        plan_mat = sio.loadmat('Plan.mat', squeeze_me=True, struct_as_record=False)
        block_mat = sio.loadmat('Block.mat', squeeze_me=True, struct_as_record=False)
        params_mat = sio.loadmat('Params.mat', squeeze_me=True, struct_as_record=False)

        Plan = mat_obj_to_dict(plan_mat['Plan'])
        Block = mat_obj_to_dict(block_mat['Block'])
        Params = mat_obj_to_dict(params_mat['Params'])

        if hasattr(Block['Zone_main'], 'astype'): Block['Zone_main'] = Block['Zone_main'].astype(int)
        if isinstance(Block['ModCov'], np.ndarray) and Block['ModCov'].dtype == 'object':
            Block['ModCov'] = Block['ModCov'].tolist()
        if 'Water' in Block:
            if 'coordinate' in Block['Water'] and isinstance(Block['Water']['coordinate'], np.ndarray):
                if Block['Water']['coordinate'].dtype == 'object':
                    Block['Water']['coordinate'] = Block['Water']['coordinate'].tolist()
            if 'V' in Block['Water'] and isinstance(Block['Water']['V'], np.ndarray):
                if Block['Water']['V'].dtype == 'object':
                    Block['Water']['V'] = Block['Water']['V'].tolist()

        print("数据加载成功，开始运行...")
        Record = AQMOPO(Plan, Block, Params)
        print("\n算法运行结束！")

        plt.figure()
        n_obj = Record['BestCost'].shape[0]
        for i in range(n_obj): plt.plot(Record['BestCost'][i, :], label=f'Obj {i + 1}')
        plt.title('Convergence');
        plt.legend();
        plt.show()

    except Exception as e:
        print(f"运行出错: {e}")
        import traceback;

        traceback.print_exc()