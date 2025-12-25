import numpy as np


def calCovMap(Chromo, Block, Map_Fast):
    """
    生成每个 UUV 的覆盖领地地图

    参数:
    Chromo: 个体对象，包含 Task 属性 (list of lists)
    Block: 环境对象，包含 Zone (用于获取尺寸)
    Map_Fast: list of numpy arrays, 预计算的每个任务块的覆盖掩码 (0/1矩阵)

    返回:
    CovMap: list of numpy arrays, 每个元素是一个 UUV 的覆盖地图
            (0 表示该 UUV 的覆盖区, 1 表示非覆盖区)
    """

    # 1. 获取基础信息
    # 假设 Chromo['Task'] 是一个列表，长度即为 UUV 数量
    n_UUV = len(Chromo['Task'])

    # 获取地图尺寸
    # 假设 Block['Zone'] 是 numpy array
    map_shape = Block['Zone'].shape

    CovMap = []

    # 2. 遍历每个 UUV
    for i in range(n_UUV):
        # 初始化 Box (累加器)，全 0
        Box = np.zeros(map_shape)

        # 获取该 UUV 分配的任务块索引列表
        # 假设 Chromo['Task'][i] 里的索引已经是 0-based (Python 风格)
        # 如果是 MATLAB 原始数据导入的 (1-based)，需要减 1
        task_indices = Chromo['Task'][i]

        # 3. 叠加所有分配的任务块
        for n_select in task_indices:
            # 确保索引不越界
            if n_select < len(Map_Fast):
                # 将对应的任务块掩码加到 Box 上
                # Map_Fast 里的元素应该是 numpy array，直接相加
                Box = Box + Map_Fast[n_select]

        # 4. 二值化处理
        # 只要值大于 0，就标记为 1 (代表被覆盖)
        Box = (Box > 0).astype(int)  # 或者 float

        # 5. 反转生成最终地图
        # 1 - Box: 覆盖区变为 0，背景变为 1
        # 这种格式常用于路径规划 (0=free, 1=obstacle)
        cov_map_i = 1 - Box

        CovMap.append(cov_map_i)

    return CovMap