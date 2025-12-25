import numpy as np
import random


def measurementQ(Q, Centre):
    """
    根据量子矩阵 Q 对任务进行坍缩测量（分配），并生成分配结果表

    参数:
    Q: numpy array, 量子概率幅矩阵 (N_Q x N_bit)
    Centre: numpy array, 任务点中心坐标 (N_Q x 2)

    返回:
    Task: list of lists, 每个子列表包含该 UUV 分配到的任务索引
    Cov2Task: numpy array, 分配结果汇总表 [x, y, uuv_idx]
    """

    # 1. 获取尺寸
    # N_Q: 任务数量, N_bit: UUV 数量
    N_Q, N_bit = Q.shape

    # 初始化 Task 列表，对应 MATLAB 的 cell(N_bit, 1)
    Task = [[] for _ in range(N_bit)]

    # 2. 遍历每一个任务，决定它归谁
    for i in range(N_Q):
        # 取出第 i 个任务对应的 Q 值行
        Box = Q[i, :].copy()

        # 平方得到概率 (Born 规则)
        Box = Box ** 2

        # 计算概率总和
        dp = np.sum(Box)

        # --- 轮盘赌选择 (Roulette Wheel Selection) ---
        n2Bit = -1  # 初始化
        sumP = 0

        # 生成 [0, dp] 之间的随机数
        randNum = random.random() * dp

        # 寻找随机数落在哪个区间
        for rn in range(N_bit):
            sumP = sumP + Box[rn]
            if sumP >= randNum:
                n2Bit = rn
                break

        # 防止浮点数误差导致没选中 (极少数情况 randNum 正好等于 dp)
        if n2Bit == -1:
            n2Bit = N_bit - 1

        # 3. 记录分配结果
        # 将任务索引 i 分配给选中的 UUV (n2Bit)
        Task[n2Bit].append(i)

    # 4. 生成 Cov2Task 汇总表
    Cov2Task_list = []

    for j in range(N_bit):
        # 遍历第 j 个 UUV 的所有任务
        for num in Task[j]:
            # num 是任务的索引
            cx = Centre[num, 0]
            cy = Centre[num, 1]

            # 记录: [X, Y, UUV编号]
            # 这里的 j 是 0-based 索引
            Cov2Task_list.append([cx, cy, j])

    # 转为 numpy 数组
    if len(Cov2Task_list) > 0:
        Cov2Task = np.array(Cov2Task_list)
    else:
        Cov2Task = np.empty((0, 3))

    return Task, Cov2Task