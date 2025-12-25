import numpy as np


def sumProbQ(Block, Centre, Table, n_bit):
    """
    计算基于邻域重叠面积加权的概率矩阵

    参数:
    Block: 包含 R_cov (覆盖半径) 的字典
    Centre: 当前个体的候选中心点坐标矩阵 (n_c x 2)
    Table: 包含其他个体信息的列表/数组 (通常由 makeTableQ 生成)
           Table[j][0] 是坐标 [x, y], Table[j][1] 是 Q向量
    n_bit: 每一行的概率向量长度 (通常对应 UUV 数量)

    返回:
    P: 计算出的概率矩阵 (n_c x n_bit)
    """

    # 1. 获取参数
    n_c = len(Centre)
    r = Block['R_cov']

    # 初始化概率矩阵
    P = np.zeros((n_c, n_bit))

    # 2. 遍历每一个中心点
    for i in range(n_c):
        cx = Centre[i, 0]
        cy = Centre[i, 1]

        P_box = np.zeros(n_bit)
        n_sum = 0

        # 3. 遍历 Table 中的每一个邻居
        # 假设 Table 是列表或 array，长度为行数
        for j in range(len(Table)):
            # 获取邻居坐标 (假设 Table 结构为 [[coord, Q], ...])
            tx = Table[j][0][0]  # 根据 MATLAB Table{j,1}(1) 推断结构
            ty = Table[j][0][1]

            # 计算距离
            dL = np.sqrt((cx - tx) ** 2 + (cy - ty) ** 2)

            # 4. 计算圆的相交面积
            # 只有当距离小于 2倍半径时，才会有交集 (且距离不能为0，虽在这个场景下距离0代表重合)
            # 增加 1e-6 是为了防止 dL=0 导致的除零错误，或 dL=2r 导致的数值误差
            if dL < 2 * r - 1e-9:
                # 计算圆心角 theta
                # np.arccos 输入必须在 [-1, 1] 之间
                val = (dL / 2.0) / r
                theta = 2 * np.arccos(val)

                # 计算扇形面积
                area_sector = theta * (r ** 2) / 2.0

                # 计算三角形面积
                # tan(theta/2)
                area_tri = (dL ** 2) * np.tan(theta / 2.0) / 4.0

                # 相交面积
                area_intersect = 2 * (area_sector - area_tri)

                if area_intersect > 0:
                    # 获取邻居的 Q 向量
                    Q_pop = np.array(Table[j][1])

                    # 平方得到概率 P_pop
                    P_pop = Q_pop ** 2

                    # 加权累加
                    # 权重系数保持与 MATLAB 代码一致
                    weight = area_intersect / ((2 * np.pi * r) ** 2)
                    P_box = P_box + P_pop * weight

                    n_sum += 1

        # 5. 归一化处理
        if n_sum == 0:
            # 如果没有邻居，使用均匀分布
            P_box = (1.0 / n_bit) * np.ones(n_bit)
        else:
            # 归一化，防止除以 0
            total_p = np.sum(P_box)
            if total_p > 0:
                P_box = P_box / total_p
            else:
                P_box = (1.0 / n_bit) * np.ones(n_bit)

        P[i, :] = P_box

    return P