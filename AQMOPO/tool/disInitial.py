import numpy as np


def disInitial(Initial, Centre_Fast):
    """
    计算初始点到所有覆盖块中心点的欧氏距离

    参数:
    Initial: 初始点坐标 (list 或 numpy array), 例如 [x, y]
    Centre_Fast: 所有覆盖块中心的坐标矩阵 (numpy array), 形状为 (n, 2)

    返回:
    D: 距离数组 (numpy array), 包含从 Initial 到每个 Centre 的距离
    """

    # 确保输入是 numpy 数组，方便计算
    Initial = np.array(Initial)
    Centre_Fast = np.array(Centre_Fast)

    # 获取中心点的数量 (行数)
    n = Centre_Fast.shape[0]

    # 初始化距离数组
    D = np.zeros(n)

    # 方法 1：使用循环 (还原 MATLAB 逻辑，易于理解)
    # for i in range(n):
    #     dist = np.sqrt((Initial[0] - Centre_Fast[i, 0])**2 + (Initial[1] - Centre_Fast[i, 1])**2)
    #     D[i] = dist

    # 方法 2：使用 Numpy 矢量化计算 (推荐，更高效，更 Pythonic)
    # axis=1 表示沿着"行"的方向求范数（即求每一行的向量长度）
    # Initial - Centre_Fast 会利用广播机制，把 Initial 减去 Centre_Fast 的每一行
    diff = Initial - Centre_Fast
    D = np.linalg.norm(diff, axis=1)

    return D