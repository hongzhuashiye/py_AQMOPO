import numpy as np
from scipy.special import gamma


def levy(n, m, beta):
    """
    生成符合 Levy 分布的随机步长 (Mantegna 算法)

    参数:
    n: int, 输出矩阵的行数
    m: int, 输出矩阵的列数
    beta: float, Levy 分布参数 (通常 1.5)

    返回:
    z: numpy array, 形状为 (n, m) 的 Levy 随机数矩阵
    """

    # 1. 计算分子 num
    # np.sin 使用弧度制，np.pi 是圆周率
    num = gamma(1 + beta) * np.sin(np.pi * beta / 2)

    # 2. 计算分母 den
    # ** 是幂运算符号
    den = gamma((1 + beta) / 2) * beta * (2 ** ((beta - 1) / 2))

    # 3. 计算 sigma_u
    sigma_u = (num / den) ** (1 / beta)

    # 4. 生成正态分布随机数 u 和 v
    # np.random.normal(均值, 标准差, 形状)
    u = np.random.normal(0, sigma_u, (n, m))
    v = np.random.normal(0, 1, (n, m))

    # 5. 计算最终的 Levy 步长 z
    # abs() 取绝对值
    z = u / (np.abs(v) ** (1 / beta))

    return z