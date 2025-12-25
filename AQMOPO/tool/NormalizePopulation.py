import numpy as np


# 假设 UpdateIdealPoint 和 PerformScalarizing 已经定义在上下文中
# 如果您是单独运行这段代码，请确保把之前生成的这两个函数也粘贴进去

def NormalizePopulation(Pop, Params):
    """
    对种群进行归一化处理 (NSGA-III 核心步骤)

    参数:
    Pop: 列表，种群列表，每个元素是字典
    Params: 字典，包含 'zmin', 'zmax', 'smin' 等参数

    返回:
    Pop: 更新后的种群 (增加了 'NormalizedCost' 字段)
    Params: 更新后的参数
    """

    # 1. 更新理想点 zmin
    # 调用之前翻译好的 UpdateIdealPoint 函数
    Params['zmin'] = UpdateIdealPoint(Pop, Params.get('zmin'))
    zmin = Params['zmin']

    # 2. 计算平移后的目标值 fp (Translated Objectives)
    # fp = f(x) - zmin
    # 先提取所有个体的 Cost
    costs = np.array([ind['Cost'] for ind in Pop]).T  # 转置为 (M, N_pop)

    # 确保 zmin 是列向量以便广播，或者利用 numpy 自动广播
    # zmin shape (M,) -> costs shape (M, N) 可以直接减
    zmin_vec = zmin.flatten().reshape(-1, 1)  # (M, 1)

    fp = costs - zmin_vec

    # 3. 更新极值点 (Extreme Points) 和 zmax
    # 为了传给 PerformScalarizing，我们需要把 fp 传进去 (注意那个函数接收的是 translated values)
    Params = PerformScalarizing(fp, Params)
    zmax = Params['zmax']

    # 4. 计算超平面截距 a
    a = FindHyperplaneIntercepts(zmax)

    # 5. 计算归一化成本 NormalizedCost
    # NormalizedCost = fp / a
    # a 是 (M, 1) 或者是 (M,)，我们需要小心除法
    a_vec = a.flatten().reshape(-1, 1)

    # 防止截距为 0 或极小导致的除以零错误
    # 如果截距太小，说明该维度极值点和理想点重合，通常用 epsilon 这里的逻辑
    # 在标准 NSGA-III 中，如果截距无效，通常直接用最大值代替，但这里我们尽量遵照 MATLAB 代码逻辑
    a_vec[np.abs(a_vec) < 1e-6] = 1e-6

    normalized_fp = fp / a_vec

    # 将归一化结果存回 Pop
    for i in range(len(Pop)):
        Pop[i]['NormalizedCost'] = normalized_fp[:, i]  # 取第 i 列

    return Pop, Params


def FindHyperplaneIntercepts(zmax):
    """
    计算超平面截距
    原理：求解线性方程组 w * zmax = 1，然后 a = 1/w

    参数:
    zmax: numpy array, 形状 (M, M), 每一列是一个轴上的极值点坐标

    返回:
    a: numpy array, 形状 (M, 1), 截距向量
    """

    M = zmax.shape[0]

    # MATLAB: w = ones(1, M) / zmax
    # 这等价于解方程: w @ zmax = ones
    # 转置一下变成标准形式: zmax.T @ w.T = ones.T
    # Ax = b -> A = zmax.T, x = w.T, b = ones

    A = zmax.T
    b = np.ones(M)

    try:
        # 使用最小二乘法求解，比 solve 更稳健 (处理矩阵奇异的情况)
        # rcond=None 使用默认值
        x, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)

        # x 就是 w.T
        w = x

        # 计算截距 a = 1/w
        # 如果 w 中有 0 或负数，可能会导致截距异常，这在进化算法初期很常见
        # 但这里我们只做直接翻译

        # 防止除以 0
        w[np.abs(w) < 1e-9] = 1e-9
        a = 1.0 / w

    except np.linalg.LinAlgError:
        # 如果解方程完全失败 (极罕见)，回退到使用 zmax 的对角线或最大值
        # 这里为了保持代码健壮性给一个默认值，或者直接返回 zmax 的每一行最大值
        a = np.max(zmax, axis=1)

    # 确保返回列向量
    return a.reshape(-1, 1)