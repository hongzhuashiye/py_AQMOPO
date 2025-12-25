import numpy as np


def GenerateReferencePoints(M, p):
    """
    生成 Das and Dennis 参考点 (归一化平面上的均匀点)

    参数:
    M: int, 目标数量 (维度)
    p: int, 每个维度的划分份数 (决定参考点的密度)

    返回:
    Zr: numpy array, 形状为 (M, N_points), 每一列是一个参考点
    """

    # 1. 获取所有整数分拆方案 (和为 p)
    # 对应 MATLAB: GetFixedRowSumIntegerMatrix(M, p)
    # 结果是一个 (N_points, M) 的矩阵
    integer_matrix = GetFixedRowSumIntegerMatrix(M, p)

    # 2. 转置并归一化
    # MATLAB: ...' / p
    # Python: .T 是转置， / p 是除法
    Zr = integer_matrix.T / p

    return Zr


def GetFixedRowSumIntegerMatrix(M, RowSum):
    """
    递归生成和为 RowSum 的 M 个非负整数的所有组合

    参数:
    M: int, 元素个数 (维度)
    RowSum: int, 总和

    返回:
    A: numpy array, 形状为 (N_combinations, M)
    """

    # 1. 错误检查 (对应 MATLAB 的 if M < 1 ...)
    if M < 1:
        raise ValueError("M must be >= 1")

    # 2. 递归基准情况：如果只剩 1 个维度 (对应 if M == 1)
    # 那么这个维度必须取剩下的所有值 RowSum
    if M == 1:
        return np.array([[RowSum]])

    # 3. 递归递推
    A_list = []  # 使用列表收集结果，比 numpy vstack 更快

    # 第一个维度可以取 0 到 RowSum 之间的任意整数 i
    for i in range(RowSum + 1):
        # 剩下的 M-1 个维度，需要分剩下的 RowSum - i
        # 递归调用
        B = GetFixedRowSumIntegerMatrix(M - 1, RowSum - i)

        # 构造当前列：全都是 i，长度等于 B 的行数
        # 对应 MATLAB: i * ones(size(B, 1), 1)
        current_col = np.full((B.shape[0], 1), i)

        # 水平拼接：把当前维度的 i 和后面维度的方案 B 拼起来
        # 对应 MATLAB: [..., B]
        block = np.hstack((current_col, B))

        # 收集结果
        A_list.append(block)

    # 4. 将列表垂直堆叠成一个大矩阵
    # 对应 MATLAB: A = [A; ...]
    if len(A_list) > 0:
        A = np.vstack(A_list)
    else:
        A = np.empty((0, M))

    return A


# --- 测试代码 (可选，用于验证) ---
if __name__ == "__main__":
    # 例子：3个目标，切2刀
    M_test = 3
    p_test = 2
    Zr = GenerateReferencePoints(M_test, p_test)
    print(f"M={M_test}, p={p_test} 的参考点矩阵 Zr (每一列是一个点):")
    print(Zr)
    # 预期输出应该包含 [1,0,0], [0,1,0], [0,0,1], [0.5,0.5,0], [0.5,0,0.5], [0,0.5,0.5] 的组合