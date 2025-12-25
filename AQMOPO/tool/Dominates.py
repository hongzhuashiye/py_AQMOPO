import numpy as np


def Dominates(x, y):
    """
    判断解 x 是否支配解 y (Pareto Dominance)
    假设是最小化问题 (值越小越好)

    参数:
    x: 字典(包含 'Cost' 键) 或 numpy array/list (直接是成本向量)
    y: 字典(包含 'Cost' 键) 或 numpy array/list (直接是成本向量)

    返回:
    flag: bool, 如果 x 支配 y 返回 True, 否则返回 False
    """

    # 1. 预处理：如果输入是字典（个体对象），提取 Cost 值
    # 对应 MATLAB 的 if isstruct(x)
    if isinstance(x, dict) and 'Cost' in x:
        val_x = np.array(x['Cost'])
    else:
        val_x = np.array(x)

    if isinstance(y, dict) and 'Cost' in y:
        val_y = np.array(y['Cost'])
    else:
        val_y = np.array(y)

    # 确保是一维数组，方便比较
    val_x = val_x.flatten()
    val_y = val_y.flatten()

    # 2. 核心判断逻辑
    # all(x <= y): 在所有目标上，x 都不比 y 差 (值越小越好)
    condition1 = np.all(val_x <= val_y)

    # any(x < y): 至少在一个目标上，x 比 y 好 (严格更小)
    condition2 = np.any(val_x < val_y)

    # 两个条件同时满足才叫支配
    flag = condition1 and condition2

    return flag