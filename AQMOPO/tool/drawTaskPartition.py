import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
import matplotlib.cm as cm


def drawTaskPartition(Individual, Block):
    """
    可视化 UUV 的任务区域划分

    参数:
    Individual: 字典，种群中的一个个体 (例如 F1[0])，必须包含 'CovMap'
    Block: 字典，包含地图信息 'Zone_main'
    """

    # 1. 获取地图尺寸
    # Block['Zone_main'] 是 numpy array
    rows, cols = Block['Zone_main'].shape

    # 2. 初始化绘图矩阵 (画布)
    # 0 代表背景
    partition_map = np.zeros((rows, cols))

    # 3. 获取 UUV 数量
    # Individual['CovMap'] 是一个列表，包含每个 UUV 的覆盖矩阵
    n_UUV = len(Individual['CovMap'])

    # 4. 遍历每个 UUV，填色
    for i in range(n_UUV):
        # 获取当前 UUV 的覆盖矩阵 (0=覆盖, 1=背景，根据 calCovMap 逻辑)
        cov_map = Individual['CovMap'][i]

        # 4.1 生成掩码
        # 逻辑反转：我们需要 1=覆盖
        # (1 - cov_map) > 0.5  (用 0.5 作为浮点数容差)
        mask = (1 - cov_map) > 0.5

        # 4.2 赋值
        # 在 Python 中，i 是从 0 开始的 (0, 1, 2...)
        # 为了让背景 0 和第一个 UUV 区分开，我们将 UUV 编号记为 i + 1
        # 即: UUV0 -> 1, UUV1 -> 2 ...
        partition_map[mask] = i + 1

    # 5. 绘图
    plt.figure(figsize=(10, 8))

    # 5.1 构建颜色表
    # 我们需要一种颜色表，第 0 个颜色是白色，后面是彩虹色

    # 获取 jet 颜色表中的 n_UUV 种颜色
    # jet 是 MATLAB 默认风格，也可以换成 'viridis', 'plasma' 等
    cmap_base = plt.get_cmap('jet')

    # 生成从 0 到 1 的 n_UUV 个颜色值
    color_list = [cmap_base(x) for x in np.linspace(0, 1, n_UUV)]

    # 在最前面插入白色 [R, G, B, Alpha]
    white = np.array([1.0, 1.0, 1.0, 1.0])
    color_list.insert(0, white)

    # 创建自定义颜色映射对象
    custom_cmap = colors.ListedColormap(color_list)

    # 5.2 显示图像
    # origin='lower' 对应 MATLAB set(gca, 'YDir', 'normal')
    # 确保坐标轴原点在左下角
    img = plt.imshow(partition_map, cmap=custom_cmap, origin='lower')

    # 5.3 设置颜色条
    # 刻度位置：0, 1, 2 ... n_UUV
    cbar = plt.colorbar(img, ticks=range(n_UUV + 1))
    cbar.set_label('UUV Index (0 = Background)')

    # 5.4 美化图表
    plt.title('UUV Task Area Partition (Visualization)')
    plt.xlabel('X Coordinate')
    plt.ylabel('Y Coordinate')

    # 绘制边界 (如果有)
    if 'Border_main' in Block and len(Block['Border_main']) > 0:
        bm = Block['Border_main']
        # 注意: plot(x, y)，而矩阵索引通常是 (row, col) -> (y, x)
        # 假设 Border_main 存的是 [row, col]
        plt.plot(bm[:, 1], bm[:, 0], 'k-', linewidth=2, label='Boundary')
        plt.legend()

    plt.tight_layout()
    plt.show()

# --- 使用示例 ---
# 假设已经运行了 AQMOPO 并且有了 F1 和 Block
# drawTaskPartition(F1[0], Block)