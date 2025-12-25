import numpy as np


def makeTableQ(Pop):
    """
    构建包含所有个体量子概率信息的查找表

    参数:
    Pop: 列表，种群列表，每个元素是字典，必须包含 'Task', 'Centre', 'TaskQ'

    返回:
    Table: 列表，每个元素是 [坐标, Q向量]
           Table[k][0] 是 numpy array (2,) 代表坐标
           Table[k][1] 是 numpy array (n_UUV,) 代表 Q 值向量
    """

    Table = []

    # 1. 第一层循环：遍历种群
    for i in range(len(Pop)):
        # 获取当前个体的数据
        tasks = Pop[i]['Task']  # list of lists
        centre = Pop[i]['Centre']  # numpy array (N_tasks, 2)
        task_q = Pop[i]['TaskQ']  # numpy array (N_tasks, n_UUV)

        # 2. 第二层循环：遍历每个 UUV
        for j in range(len(tasks)):
            uuv_tasks = tasks[j]

            # 3. 第三层循环：遍历该 UUV 的所有任务
            for num in uuv_tasks:
                # num 是任务块的索引

                # 提取坐标
                coord = centre[num, :]  # 复制切片

                # 提取对应的 Q 向量
                q_vec = task_q[num, :]  # 复制切片

                # 存入列表
                # 结构: [坐标, Q向量]
                Table.append([coord, q_vec])

    return Table