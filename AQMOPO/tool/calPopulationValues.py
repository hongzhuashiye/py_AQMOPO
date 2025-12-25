import numpy as np


def calPopulationValues(Chromo, Plan, Block, Map_Fast):
    """
    计算个体的目标函数值 (Cost)

    参数:
    Chromo: 字典，包含 Task, Centre, DisInitial, Dis, DirWater, CovMap
    Plan: 字典，包含 Initial, v_UUV, p_task, R
    Block: 字典，包含 ModCov, Zone, nPoint_main, Border_main
    Map_Fast: 列表，包含预计算的覆盖掩码 (numpy arrays)

    返回:
    Value: numpy array, 形状为 (3, 1), 包含 [距离成本, 均衡成本, 规则成本]
    """

    # --- 1. 解包参数 ---
    n_UUV = len(Chromo['Task'])
    # Chromo['Centre'] 是 numpy array
    n_cov = Chromo['Centre'].shape[0]

    Initial = Plan['Initial']
    v_UUV = Plan['v_UUV']
    p_task = Plan['p_task']
    ModCov = Block['ModCov']
    # 假设 ModCov 是 list 或 array，半径约为长度的一半
    R_mod = len(ModCov) / 2.0

    # --- 2. 计算距离成本 (Objective 1: Distance) ---
    dis_task = np.zeros(n_UUV)

    for i in range(n_UUV):
        # 获取任务索引 (假设已经是 0-based)
        # 如果原始数据是 MATLAB 1-based, 这里的索引列表应该在读取时已经减过 1
        index_dis = Chromo['Task'][i]

        if len(index_dis) > 1:
            # 这里的 index_dis 是列表，作为索引去取 array
            # Box_Initial: 任务点到起点的距离
            box_initial = Chromo['DisInitial'][index_dis]

            # Box_Dis: 任务点之间的距离矩阵
            # np.ix_ 用于生成网格索引
            box_dis = Chromo['Dis'][np.ix_(index_dis, index_dis)]

            # 计算 TSP 近似路径长度 + 进出成本
            # disCal 返回路径长度，min(box_initial)*2 估算往返最近点的距离
            path_len = disCal(box_dis)
            dis_task[i] = path_len + np.min(box_initial) * 2

        elif len(index_dis) == 1:
            # 只有一个点，直接算往返
            dis_task[i] = Chromo['DisInitial'][index_dis[0]] * 2
        else:
            dis_task[i] = 0

    # 计算归一化分母
    # Block['Zone'] 是 numpy array，len() 取第一维长度 (行数)
    zone_len = len(Block['Zone'])
    dis_all = 2 * (Block['nPoint_main'] / (np.pi * R_mod ** 2)) * zone_len

    if dis_all == 0: dis_all = 1  # 防止除以0
    value_dis = np.sum(dis_task) / dis_all

    # --- 3. 计算均衡成本 (Objective 2: Equilibrium) ---
    T_sum = np.zeros(n_UUV)

    for i in range(n_UUV):
        t_move = dis_task[i] / v_UUV

        # 计算覆盖面积
        index_dis = Chromo['Task'][i]
        box_accum = np.zeros(Block['Zone'].shape)

        for n_select in index_dis:
            # 叠加覆盖掩码
            if n_select < len(Map_Fast):
                box_accum = box_accum + Map_Fast[n_select]

        # 二值化并求和 (计算格子数)
        s_task = np.sum(box_accum > 0)

        t_task = s_task / p_task
        T_sum[i] = t_move + t_task

    # 计算变异系数
    t_mean = np.mean(T_sum)
    t_std = np.std(T_sum, ddof=1)  # ddof=1 对应 MATLAB 默认行为

    if t_mean > 0:
        value_equil = t_std / t_mean
    else:
        value_equil = 0

    value_equil = (value_equil ** 0.1) / 2.0

    # --- 4. 计算转弯/规则成本 (Objective 3: Rules/Turning) ---
    Dir_water = Chromo['DirWater']

    # 确定边界 (假设 Border_main 是 [x, y] 的列表或数组)
    # Python 索引 0-based，MATLAB 1-based。
    # 假设 Border_main 的数值是基于 1-based 的坐标，需要小心转换。
    # 这里为了保持算法逻辑一致，我们假设 Zone 坐标系和 Border 坐标系匹配。
    # 如果 Border_main 存的是索引，我们在循环访问 Zone 时要注意范围。

    bm = Block['Border_main']
    # 这里的 min/max 逻辑是用来框定扫描范围的
    xmin_main = max(0, int(np.min(bm[:, 0])) - 1)  # -1 转 0-based
    ymin_main = max(0, int(np.min(bm[:, 1])) - 1)

    rows, cols = Block['Zone'].shape
    xmax_main = min(int(np.max(bm[:, 0])), rows - 1)
    ymax_main = min(int(np.max(bm[:, 1])), cols - 1)

    n_turn = np.zeros(n_UUV)

    for i in range(n_UUV):
        cov_map = Chromo['CovMap'][i]  # 0是覆盖区，1是背景 (根据 calCovMap 逻辑)

        # 提取水流方向符号
        # numpy sign: 0->0, pos->1, neg->-1
        sx = np.sign(Dir_water[i, 0])
        sy = np.sign(Dir_water[i, 1])

        # 参数
        dd = 4 * Plan['R']

        # --- Case 1: 水流主要沿 X 轴 (sx=0 or very small)，扫描线沿 Y 轴扫描 ---
        # 注意: 原 MATLAB 代码 sign(Dir_water(i, 1)) == 0 意味着 X 分量为 0，流向是纯 Y。
        # 此时它固定 x，遍历 y，这是在扫描竖线。
        if sx == 0:
            dn = 0
            # 扫描线 x 坐标
            x = xmin_main + dd / 2 + dn * dd

            while x <= xmax_main:
                flag = 0  # 0: outside (value 1 in CovMap), 1: inside (value 0 in CovMap)
                ix = int(round(x))
                if not (0 <= ix < rows):
                    dn += 1
                    x = xmin_main + dd / 2 + dn * dd
                    continue

                for y in range(ymin_main, ymax_main + 1):
                    val = cov_map[ix, y]

                    # MATLAB: CovMap 0=Task, 1=Empty
                    # Logic:
                    # flag=0 (out) && val=0 (in) -> Enter -> flag=1, Turn++
                    # flag=1 (in) && val=1 (out) -> Leave -> flag=0, Turn++
                    # flag=1 (in) && val=0 (in) && end of line -> Leave -> Turn++

                    if flag == 0 and val == 0:
                        flag = 1
                        n_turn[i] += 1
                    elif flag == 1 and val == 1:
                        flag = 0
                        n_turn[i] += 1
                    elif flag == 1 and val == 0 and y == ymax_main:
                        flag = 0
                        n_turn[i] += 1

                dn += 1
                x = xmin_main + dd / 2 + dn * dd

        # --- Case 2: 水流主要沿 Y 轴，扫描线沿 X 轴扫描 ---
        elif sy == 0 and sx != 0:
            dn = 0
            y = ymin_main + dd / 2 + dn * dd

            while y <= ymax_main:
                flag = 0
                iy = int(round(y))
                if not (0 <= iy < cols):
                    dn += 1
                    y = ymin_main + dd / 2 + dn * dd
                    continue

                for x in range(xmin_main, xmax_main + 1):
                    val = cov_map[x, iy]

                    if flag == 0 and val == 0:
                        flag = 1
                        n_turn[i] += 1
                    elif flag == 1 and val == 1:
                        flag = 0
                        n_turn[i] += 1
                    elif flag == 1 and val == 0 and x == xmax_main:
                        flag = 0
                        n_turn[i] += 1

                dn += 1
                y = ymin_main + dd / 2 + dn * dd

        # --- Case 3: 斜向扫描 (同号) ---
        elif sx == sy:
            # 计算步长向量
            v_len = np.sqrt(Dir_water[i, 0] ** 2 + Dir_water[i, 1] ** 2)
            dd_adjusted = dd * v_len / abs(Dir_water[i, 1])
            ddx = abs(Dir_water[i, 0]) / v_len
            ddy = abs(Dir_water[i, 1]) / v_len

            dn = 0
            # 计算起始点 xx (稍微复杂的几何推导，直接复用原逻辑)
            ratio = abs(Dir_water[i, 0]) / abs(Dir_water[i, 1])
            xx_start = xmin_main - ymax_main * ratio + dd / 2
            xx = xx_start + dn * dd_adjusted

            xx_limit = xmax_main - ymin_main * ratio

            while xx <= xx_limit:
                flag = 0
                ddn = 0
                # 沿斜线行走
                curr_x = xx + ddn * ddx
                curr_y = ddn * ddy  # 这里 y 从 0 开始增加，原代码逻辑似乎是相对偏移

                # 这里的 y 逻辑在 MATLAB 代码里是从 0 开始递增的
                # 但我们需要它落在 [ymin_main, ymax_main] 区间内才有效
                # 原代码: y = ddn * ddy -> y 是绝对坐标? 不，它是相对于某基准的?
                # 原代码: while y <= ymax_mian ... if y >= ymin_mian
                # 这说明 curr_y 是绝对坐标。

                ix = int(round(curr_x))
                iy = int(round(curr_y))

                # 只要 y 还没超出上界，就一直走
                while iy <= ymax_main:
                    # 只有在地图范围内才检查
                    if xmin_main <= ix <= xmax_main and ymin_main <= iy:
                        val = cov_map[ix, iy]
                        if flag == 0 and val == 0:
                            flag = 1
                            n_turn[i] += 1
                        elif flag == 1 and val == 1:
                            flag = 0
                            n_turn[i] += 1
                        elif flag == 1 and val == 0 and iy >= ymax_main:  # 撞墙
                            flag = 0
                            n_turn[i] += 1
                    # 出了右边界，也算结束一段
                    elif flag == 1 and ix >= xmax_main:
                        flag = 0
                        n_turn[i] += 1

                    ddn += 1
                    curr_x = xx + ddn * ddx
                    curr_y = ddn * ddy
                    ix = int(round(curr_x))
                    iy = int(round(curr_y))

                dn += 1
                xx = xx_start + dn * dd_adjusted

        # --- Case 4: 斜向扫描 (异号) ---
        elif sx != sy:
            v_len = np.sqrt(Dir_water[i, 0] ** 2 + Dir_water[i, 1] ** 2)
            dd_adjusted = dd * v_len / abs(Dir_water[i, 1])
            ddx = abs(Dir_water[i, 0]) / v_len
            ddy = abs(Dir_water[i, 1]) / v_len

            dn = 0
            ratio = abs(Dir_water[i, 0]) / abs(Dir_water[i, 1])
            xx_start = xmin_main + ymin_main * ratio + dd / 2
            xx = xx_start + dn * dd_adjusted
            xx_limit = xmax_main + ymax_main * ratio

            while xx <= xx_limit:
                flag = 0
                ddn = 0
                # 这里 x 是减小的 (因为异号，斜率是负的?)
                curr_x = xx - ddn * ddx
                curr_y = ddn * ddy

                ix = int(round(curr_x))
                iy = int(round(curr_y))

                while iy <= ymax_main:
                    if xmin_main <= ix <= xmax_main and ymin_main <= iy:
                        val = cov_map[ix, iy]
                        if flag == 0 and val == 0:
                            flag = 1
                            n_turn[i] += 1
                        elif flag == 1 and val == 1:
                            flag = 0
                            n_turn[i] += 1
                        elif flag == 1 and val == 0 and iy >= ymax_main:
                            flag = 0
                            n_turn[i] += 1
                    # 出了左边界
                    elif flag == 1 and ix <= xmin_main:
                        flag = 0
                        n_turn[i] += 1

                    ddn += 1
                    curr_x = xx - ddn * ddx
                    curr_y = ddn * ddy
                    ix = int(round(curr_x))
                    iy = int(round(curr_y))

                dn += 1
                xx = xx_start + dn * dd_adjusted

    # 归一化转弯成本
    # (Block.nPoint_main / (pi * (R_mod /2)^2)) 近似于理想覆盖所需的块数
    # * R_mod / Plan.R 调整系数
    nturn_all_denom = (Block['nPoint_main'] / (np.pi * (R_mod / 2) ** 2)) * R_mod / Plan['R']
    nturn_all_denom = round(nturn_all_denom)

    if nturn_all_denom == 0: nturn_all_denom = 1
    value_rule = np.sum(n_turn) / nturn_all_denom

    # 组合结果
    Value = np.array([[value_dis], [value_equil], [value_rule]])
    return Value


def disCal(D):
    """
    辅助函数：贪婪算法计算路径长度 (Nearest Neighbor TSP)
    D: 距离矩阵
    """
    n_cov = D.shape[0]
    if n_cov == 0:
        return 0
    if n_cov == 1:
        return 0  # 只有一个点，内部路径为0

    gn = n_cov - 1

    # Python 0-based index. Start at node 0.
    path = [0]
    dis = 0

    # 未访问节点的集合 (用 mask 或 list 维护)
    # 这里用 list 维护 unvisited indices
    # 初始 unvisited 不包含 0
    # 注意: MATLAB 代码 Index_Un = [1:n_cov]; Index_Un(path)=[] 意味着移除了已访问的

    # 我们可以维护一个 mask，True 表示未访问
    unvisited_mask = np.ones(n_cov, dtype=bool)
    unvisited_mask[0] = False

    current_node = 0

    for i in range(gn):
        # 找出所有未访问节点的索引
        unvisited_indices = np.where(unvisited_mask)[0]

        if len(unvisited_indices) == 0:
            break

        # 获取当前节点到所有未访问节点的距离
        dists = D[current_node, unvisited_indices]

        # 找到最近的
        min_idx_in_dists = np.argmin(dists)
        dis_min = dists[min_idx_in_dists]
        next_node = unvisited_indices[min_idx_in_dists]

        # 更新
        path.append(next_node)
        dis += dis_min
        unvisited_mask[next_node] = False
        current_node = next_node

    return dis