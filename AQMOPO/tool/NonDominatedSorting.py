import numpy as np


# 为了让代码完整可运行，这里包含了之前定义的 Dominates 函数
def Dominates(x, y):
    """判断 x 是否支配 y"""
    # 提取 Cost
    if isinstance(x, dict) and 'Cost' in x:
        val_x = np.array(x['Cost']).flatten()
    else:
        val_x = np.array(x).flatten()

    if isinstance(y, dict) and 'Cost' in y:
        val_y = np.array(y['Cost']).flatten()
    else:
        val_y = np.array(y).flatten()

    # x 支配 y 的条件：所有目标 x <= y 且 至少有一个目标 x < y
    return np.all(val_x <= val_y) and np.any(val_x < val_y)


def NonDominatedSorting(Pop):
    """
    执行快速非支配排序 (Fast Non-Dominated Sorting)

    参数:
    Pop: 列表，包含所有个体 (每个个体是字典，需包含 'Cost')

    返回:
    Pop: 更新后的种群列表 (增加了 'Rank', 'DominationSet', 'DominatedCount' 字段)
    F: 列表的列表 (Fronts)，F[0] 是第一层级个体的索引列表，F[1] 是第二层，以此类推
    """

    n_pop = len(Pop)

    # 1. 初始化每个个体的参数
    for i in range(n_pop):
        Pop[i]['DominationSet'] = []  # Sp: 我支配了解的集合
        Pop[i]['DominatedCount'] = 0  # np: 支配我的解的数量

    # F 用来存储分层结果，F[0] 对应 Rank 1
    F = [[]]

    # 2. 计算支配关系 (两两 PK)
    for i in range(n_pop):
        for j in range(i + 1, n_pop):
            p = Pop[i]
            q = Pop[j]

            if Dominates(p, q):
                # i 支配 j
                p['DominationSet'].append(j)
                q['DominatedCount'] += 1
            elif Dominates(q, p):
                # j 支配 i
                q['DominationSet'].append(i)
                p['DominatedCount'] += 1

        # 检查 i 是否属于第一层级
        # 注意：这里需要在内层循环结束后判断，
        # 但由于是双重循环 i 与 (i+1...N) 比，同时 i 也已经在之前的 (0...i-1) 轮中作为 q 被比过了
        # 所以到这里 DominatedCount 已经是最终结果吗？
        # 不完全是。标准的实现通常要把双层循环跑完再统一找 Rank 1。
        # 但原 MATLAB 代码在 i 循环末尾判断是利用了对称性？
        # 不，原 MATLAB 代码的逻辑其实有点风险，因为它依赖 i 和所有 j (包括 j>i) 比完。
        # 由于它是双重循环且同时更新 Pop(i) 和 Pop(j)，当 i 循环结束时，
        # Pop(i) 确实已经和 0~N 所有的都比过了 (作为 p 和 j>i 比，作为 q 和 j<i 比)。
        # 所以在 i 循环结束时判断是没问题的。

        if Pop[i]['DominatedCount'] == 0:
            Pop[i]['Rank'] = 1
            F[0].append(i)

    # 3. 分层剥洋葱 (推导 Rank 2, 3, ...)
    k = 0  # 当前处理的层级索引 (0 代表 Rank 1)

    while True:
        Q = []  # 用于存储下一层级的个体索引

        # 遍历当前层级 F[k] 中的每个个体 i
        for i in F[k]:
            p = Pop[i]

            # 遍历 p 支配的所有个体 j
            for j in p['DominationSet']:
                q = Pop[j]

                # 假装把 p 移走，q 的被支配数减 1
                q['DominatedCount'] -= 1

                # 如果 q 没人支配了，说明它属于下一层级
                if q['DominatedCount'] == 0:
                    q['Rank'] = k + 2  # k是0-based，Rank通常从1开始，所以是 (k+1)+1
                    Q.append(j)

        # 如果下一层没有个体了，结束
        if len(Q) == 0:
            break

        # 保存下一层级
        F.append(Q)
        k += 1

    return Pop, F