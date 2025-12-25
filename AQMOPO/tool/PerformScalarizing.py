import numpy as np


def PerformScalarizing(z, Params):
    """
    执行标量化操作，寻找每个目标轴上的截距点 (用于 NSGA-III 归一化)

    参数:
    z: numpy array, 形状 (M, N), 已经减去理想点 (translated) 的种群目标值
       M: 目标数量 (n_obj)
       N: 种群大小 (n_pop)
    Params: 字典, 包含 'smin', 'zmax' (如果存在)

    返回:
    Params: 更新后的字典
    """

    n_obj, n_pop = z.shape

    # 1. 初始化或获取历史记录
    # smin: 记录每个轴向上找到的最小 ASF 值
    # zmax: 记录对应的那个极值点的坐标 (M x M 矩阵，每一列是一个轴的截距点)

    # 检查 Params 中是否有有效的 smin 记录
    if 'smin' in Params and Params['smin'] is not None and len(Params['smin']) > 0:
        zmax = Params['zmax'].copy()  # 复制一份，防止直接修改原引用出问题
        smin = Params['smin'].copy()
    else:
        zmax = np.zeros((n_obj, n_obj))
        smin = np.full(n_obj, np.inf)  # 初始化为无穷大

    # 2. 遍历每一个目标轴 (Dimension)
    for j in range(n_obj):
        # 获取标量化权重向量 w (对应 MATLAB 的 Vector_scalar)
        # 这里的逻辑是：主轴权重为 1，其他轴权重为 epsilon
        vector_scalar = GetScalarizingVector(n_obj, j)

        # 计算种群中每个个体相对于当前轴的 ASF 值 (Achieved Scalarizing Function)
        # MATLAB: s(i) = max(z(:, i) ./ Vector_scalar)

        # Python 利用广播机制一次性计算:
        # z: (M, N)
        # vector_scalar: (M, 1) -> 需要 reshape 才能广播
        w_col = vector_scalar.reshape(-1, 1)

        # 计算加权值: z / w
        # 结果是一个 (M, N) 的矩阵
        weighted_z = z / w_col

        # 每个人取最大分量 (ASF 值) -> 沿着 axis=0 (目标维度) 取 max
        # s 是一个长度为 N 的向量
        s = np.max(weighted_z, axis=0)

        # 3. 找出当前种群中 ASF 最小的个体 (最好的个体)
        ind = np.argmin(s)
        sminj = s[ind]

        # 4. 更新历史记录 (PK)
        if sminj < smin[j]:
            smin[j] = sminj
            # 更新该轴的极值点坐标
            # 注意：这里取的是 z 矩阵中的第 ind 列
            zmax[:, j] = z[:, ind]

    # 将更新后的结果存回 Params
    Params['zmax'] = zmax
    Params['smin'] = smin

    return Params


def GetScalarizingVector(nObj, j):
    """
    生成辅助权重向量
    j: 当前关注的轴索引 (0-based)
    """
    epsilon = 1e-10

    # 初始化全为 epsilon
    vector_scalar = np.full(nObj, epsilon)

    # 将第 j 个分量设为 1
    vector_scalar[j] = 1.0

    return vector_scalar