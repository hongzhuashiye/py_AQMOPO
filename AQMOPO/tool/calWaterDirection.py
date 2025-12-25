import numpy as np


def calWaterDirection(Chromo, Block):
    """
    计算每个 UUV 任务区域内的平均水流方向

    参数:
    Chromo: 个体对象，包含 Task (任务分配) 和 Centre (中心点)
    Block: 包含环境信息的对象，必须包含 Zone_main, ModCov, Water

    返回:
    Dir_water: shape 为 (n_UUV, 2) 的 numpy 数组，表示归一化后的方向向量
    """

    # 1. 基础信息提取
    # 假设 Chromo.Task 是列表的列表
    n_UUV = len(Chromo['Task'])
    ModCov = Block['ModCov']

    # 计算覆盖半径 (根据 MATLAB 逻辑: 长度的一半)
    # 假设 ModCov 是 list 或 array，取其长度
    R_mod = len(ModCov) / 2.0

    # 初始化 V_water: 一个列表，每个元素存一个 UUV 收集到的所有速度向量
    V_water = [[] for _ in range(n_UUV)]

    # 2. 获取水流数据和坐标
    # 假设 Block['Water']['coordinate'] 是一个二维结构的列表或数组
    # Block['Water']['V'] 也是同样形状，存的是速度 [vx, vy]
    water_coords = Block['Water']['coordinate']
    water_V = Block['Water']['V']
    Zone_main = Block['Zone_main']

    rows = len(water_coords)
    cols = len(water_coords[0]) if rows > 0 else 0

    # 提取 Centre 数据转为 numpy 方便计算
    Centres = np.array(Chromo['Centre'])

    # 3. 遍历所有水流点
    for iw in range(rows):
        for jw in range(cols):
            # 获取当前点的坐标
            coord = water_coords[iw][jw]
            if coord is None: continue  # 防止空数据

            wx, wy = coord[0], coord[1]

            # 边界检查，防止索引越界 (Python 0-indexed)
            # 假设坐标也是 0-indexed，如果是 1-indexed 需要调整
            # 简单起见，假设 wx, wy 是直接可用的索引
            if 0 <= wx < Zone_main.shape[0] and 0 <= wy < Zone_main.shape[1]:

                # 如果该点是海洋 (Zone_main == 0)
                if Zone_main[wx, wy] == 0:

                    # 遍历每个 UUV
                    for i in range(n_UUV):
                        found_assignment = False

                        # 获取该 UUV 分配到的任务块索引列表
                        task_indices = Chromo['Task'][i]

                        # 遍历该 UUV 的所有任务块
                        for n_select in task_indices:
                            # 获取任务块中心 (注意索引修正，如果 indices 是 MATLAB 风格)
                            # 这里假设输入的 indices 已经是 0-based 或者我们手动 -1
                            # Python 通常处理数据时建议统一为 0-based
                            # 如果传入的是 MATLAB原本的索引，这里写 n_select - 1
                            sx = Centres[n_select, 0]
                            sy = Centres[n_select, 1]

                            # 计算距离平方
                            dist_sq = (wx - sx) ** 2 + (wy - sy) ** 2

                            # 如果在半径范围内
                            if dist_sq <= R_mod ** 2:
                                # 记录该点的水流速度
                                v_vec = water_V[iw][jw]  # [vx, vy]
                                V_water[i].append(v_vec)
                                found_assignment = True
                                break  # 找到归属的任务块后，跳出任务循环

                        if found_assignment:
                            break  # 找到归属的 UUV 后，跳出 UUV 循环 (不再检查其他 UUV)

    # 4. 计算平均方向 (含去噪)
    V_mean = np.zeros((n_UUV, 2))

    for i in range(n_UUV):
        data = np.array(V_water[i])

        if len(data) > 0:
            # 分别处理 X 和 Y 分量
            sum_x = 0
            sum_y = 0

            # 定义一个内部函数用来去噪求和
            def sum_clean(arr):
                if len(arr) == 0: return 0
                if len(arr) < 3: return np.sum(arr)  # 数据太少不去噪

                # 计算四分位数
                q1 = np.percentile(arr, 25)
                q3 = np.percentile(arr, 75)
                iqr = q3 - q1

                # 定义异常值范围 (1.5倍 IQR)
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr

                # 筛选正常数据
                clean_data = arr[(arr >= lower) & (arr <= upper)]
                return np.sum(clean_data)

            sum_x = sum_clean(data[:, 0])
            sum_y = sum_clean(data[:, 1])

            # 原代码逻辑：剔除异常值的和 / 原始数据总数
            # 这种写法会使最终向量模长变小，但方向受影响较小
            count = len(data)
            V_mean[i, 0] = sum_x / count
            V_mean[i, 1] = sum_y / count

        else:
            V_mean[i, :] = [0, 0]

    # 5. 归一化 (计算单位方向向量)
    Dir_water = np.zeros((n_UUV, 2))
    for i in range(n_UUV):
        vx, vy = V_mean[i, 0], V_mean[i, 1]
        norm = np.sqrt(vx ** 2 + vy ** 2)

        if norm > 1e-6:  # 防止除以 0
            Dir_water[i, 0] = vx / norm
            Dir_water[i, 1] = vy / norm
        else:
            Dir_water[i, :] = [0, 0]  # 如果没有水流或抵消为0

    return Dir_water