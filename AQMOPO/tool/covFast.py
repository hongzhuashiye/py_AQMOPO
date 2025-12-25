import numpy as np
import random


def covFast(Zone_main, ModCov):
    """
    快速覆盖算法 Python 实现

    参数:
    Zone_main: 二维 numpy 数组，0 代表需要覆盖的区域，1 代表障碍物
    ModCov: 覆盖模板，一个列表的列表，其中每个元素是一个包含 [dx, dy] 偏移量的列表或元组
            例如: [[[-1, 0], [1, 0]], [[0, -1], [0, 1]]]
            对应 MATLAB 的 cell 数组结构

    返回:
    Map_Fast, Ncoved_Fast, Centre_Fast, Link_Fast, Dis_Fast
    """

    # 获取地图尺寸
    rows, cols = Zone_main.shape

    # 初始化 Box: 1 代表待覆盖区域 (Zone_main 中为 0 的地方), 0 代表障碍或已覆盖
    Box = 1 - Zone_main

    # Zone_Fast: 用列表的列表来存储每个像素点被哪些 block 覆盖了
    # 对应 MATLAB 的 cell(size(Zone_main))
    Zone_Fast = [[[] for _ in range(cols)] for _ in range(rows)]

    Map_Fast = []  # 存储每个 block 的覆盖掩码
    Ncoved_Fast = np.zeros((rows, cols))  # 覆盖次数统计
    Centre_Fast = []  # 存储中心点坐标

    # Link_Fast 初始化为空，稍后动态扩展
    # 为了方便，我们在循环中用 list 维护，最后转 numpy
    Link_Fast_List = []

    num_block = 0  # 块计数器 (Python 从 0 开始)

    # 核心循环：只要 Box 中还有大于 0 的点（即未覆盖区域），就继续
    while np.any(Box > 0):
        # 当前 block 的覆盖地图
        current_map_fast = np.zeros((rows, cols))

        # 1. 寻找 Box 中所有值为 1 的点的坐标
        # np.argwhere 返回的是 [[row1, col1], [row2, col2], ...]
        points_s = np.argwhere(Box > 0)

        # 2. 随机选择一个点作为中心
        # random.randint 包含端点，所以要 -1
        idx = random.randint(0, len(points_s) - 1)
        sx, sy = points_s[idx]

        # 记录中心点
        Centre_Fast.append([sx, sy])

        # 3. 动态扩展 Link_Fast
        # 在 Python 中，每次循环都扩展 numpy 数组效率较低
        # 我们先为新 block 添加一行和一列的逻辑占位
        # 这里我们直接扩充 Link_Fast_List 的大小
        # 对之前的每一行添加一个 0
        for row in Link_Fast_List:
            row.append(0)
        # 添加新的一行 (长度为 num_block + 1)
        new_row = [0] * (num_block + 1)
        Link_Fast_List.append(new_row)

        # 4. 根据 ModCov 模板计算覆盖区域
        # 假设 ModCov 是一个列表的列表 (对应 MATLAB 2D cell)
        R_mod = len(ModCov)
        C_mod = len(ModCov[0]) if R_mod > 0 else 0

        for i in range(R_mod):
            for j in range(C_mod):
                offset = ModCov[i][j]

                # 检查 offset 是否非空 (对应 MATLAB 的 ~isempty)
                if offset is not None and len(offset) > 0:
                    # 计算绝对坐标 (注意 MATLAB 可能是相对偏移)
                    dx = sx + offset[0]
                    dy = sy + offset[1]

                    # 5. 边界检查 & 障碍物检查
                    # Python 索引范围: 0 <= x < rows
                    if 0 <= dx < rows and 0 <= dy < cols:
                        if Zone_main[dx, dy] == 0:
                            # 标记覆盖
                            current_map_fast[dx, dy] = 1
                            Zone_Fast[dx][dy].append(num_block)

                            # 标记为已覆盖 (从 Box 中移除)
                            Box[dx, dy] = 0

                            # 6. 处理重叠连接 (Link)
                            # 如果该点已经被之前的 block 覆盖过
                            if len(Zone_Fast[dx][dy]) > 1:
                                # 遍历之前覆盖过该点的所有 block
                                # Zone_Fast[dx][dy] 包含了当前 block，所以要遍历到倒数第二个
                                for ic in range(len(Zone_Fast[dx][dy]) - 1):
                                    prev_block_idx = Zone_Fast[dx][dy][ic]

                                    # 更新连接关系 (双向)
                                    Link_Fast_List[num_block][prev_block_idx] = 1
                                    Link_Fast_List[prev_block_idx][num_block] = 1

                            # 更新覆盖次数
                            Ncoved_Fast[dx, dy] = len(Zone_Fast[dx][dy])

        # 保存当前 block 的 Map
        Map_Fast.append(current_map_fast)
        num_block += 1

    # 循环结束，整理数据

    # 修正 num_block 数量 (因为最后一次循环加了 1，但 Python 0-index 正好对应数量)
    n_blocks = num_block

    # 将列表转换为 numpy 数组
    Centre_Fast = np.array(Centre_Fast)
    Link_Fast = np.array(Link_Fast_List)

    # 7. 计算距离矩阵 Dis_Fast
    Dis_Fast = np.full((n_blocks, n_blocks), np.inf)

    for i in range(n_blocks):
        for j in range(i, n_blocks):
            # 计算欧氏距离
            dist = np.sqrt((Centre_Fast[i, 0] - Centre_Fast[j, 0]) ** 2 +
                           (Centre_Fast[i, 1] - Centre_Fast[j, 1]) ** 2)
            Dis_Fast[i, j] = dist
            Dis_Fast[j, i] = dist

    return Map_Fast, Ncoved_Fast, Centre_Fast, Link_Fast, Dis_Fast