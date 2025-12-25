import numpy as np


def UpdateIdealPoint(Pop, zmin_prev=None):
    """
    更新理想点 (Ideal Point)，记录每个目标维度上的历史最小值。

    参数:
    Pop: 列表，种群列表，每个元素是字典，必须包含 'Cost' 键
    zmin_prev: numpy array (可选), 上一代的理想点

    返回:
    zmin: numpy array, 更新后的理想点向量
    """

    # 1. 提取当前种群的所有 Cost 值
    # 如果 Pop 为空，直接返回历史值
    if not Pop:
        return zmin_prev

    # 将所有个体的 Cost 提取出来，组成一个 (N_pop, M_obj) 的矩阵
    # 假设每个 Cost 是 (M, 1) 或 (M,)，我们需要统一格式
    current_costs = np.array([ind['Cost'] for ind in Pop])

    # 确保矩阵形状正确
    # 如果 Cost 是 (M, 1) 的列向量，squeeze 把它变成 (M,) 的一维数组
    # 最终 current_costs 应该是 (N_individuals, N_objectives)
    if current_costs.ndim == 3:
        current_costs = np.squeeze(current_costs)
    if current_costs.ndim == 1:
        # 只有一个个体或一个目标时的特殊处理
        current_costs = current_costs.reshape(1, -1)

    # 2. 找出当前这一代种群中的最小值
    # axis=0 表示沿着“行”的方向（即跨个体）找每一列的最小值
    current_min = np.min(current_costs, axis=0)

    # 3. 与历史记录 PK，更新 zmin
    if zmin_prev is None or len(zmin_prev) == 0:
        # 如果没有历史记录（第一代），当前最小就是理想点
        zmin = current_min
    else:
        # 如果有历史记录，取两者中的较小值 (逐元素比较)
        # np.minimum 是逐元素取最小 (注意与 np.min 的区别)

        # 确保 zmin_prev 也是扁平的一维数组
        zmin_prev = np.array(zmin_prev).flatten()
        current_min = current_min.flatten()

        zmin = np.minimum(zmin_prev, current_min)

    return zmin