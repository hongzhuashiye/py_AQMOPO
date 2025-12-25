import numpy as np


def AssociateToReferencePoint(Pop, Params):
    """
    将种群中的个体关联到最近的参考点 (NSGA-III 关键步骤)

    参数:
    Pop: 列表，种群列表，每个元素是字典，必须包含 'NormalizedCost'
    Params: 字典，必须包含 'Zr' (参考点矩阵, M x nZr)

    返回:
    Pop: 更新后的种群 (增加了 'AssociatedRef', 'DistanceToAssociatedRef' 字段)
    d: numpy array, 距离矩阵 (N_pop x nZr)
    rho: numpy array, 每个参考点的关联个体计数 (nZr,)
    """

    # 1. 获取参数
    # Zr 是 (M, nZr) 的矩阵
    Zr = Params['Zr']
    nZr = Zr.shape[1]
    n_pop = len(Pop)

    # 初始化计数器 rho 和距离矩阵 d
    rho = np.zeros(nZr, dtype=int)
    d = np.zeros((n_pop, nZr))

    # 2. 遍历每一个个体
    for i in range(n_pop):
        # 获取个体的归一化坐标 z (确保是列向量或者一维数组)
        # 假设 Pop[i]['NormalizedCost'] 是 (M,) 或 (M, 1)
        z = np.array(Pop[i]['NormalizedCost']).flatten()

        # 3. 遍历每一个参考点
        for j in range(nZr):
            # 获取参考点坐标 (列向量)
            ref_point = Zr[:, j]

            # 计算方向向量 w (单位向量)
            # norm 默认计算 2-范数 (Euclidean distance)
            w = ref_point / np.linalg.norm(ref_point)

            # 计算垂直距离 (Perpendicular Distance)
            # 公式: || z - (w^T * z) * w ||
            # np.dot(w, z) 计算点积 (标量)
            projection_length = np.dot(w, z)
            projection_vec = projection_length * w
            perpendicular_vec = z - projection_vec

            d[i, j] = np.linalg.norm(perpendicular_vec)

        # 4. 寻找最近的参考点
        # argmin 返回最小值的索引
        jmin = np.argmin(d[i, :])
        dmin = d[i, jmin]

        # 5. 更新个体信息
        Pop[i]['AssociatedRef'] = jmin  # 记录关联的参考点索引 (0-based)
        Pop[i]['DistanceToAssociatedRef'] = dmin

        # 6. 更新小生境计数 (Niche Count)
        rho[jmin] += 1

    return Pop, d, rho