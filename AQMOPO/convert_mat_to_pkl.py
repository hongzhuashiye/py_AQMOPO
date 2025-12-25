import scipy.io as sio
import numpy as np
import pickle
import os


def mat_obj_to_dict(mat_obj):
    """
    【核心转换函数】
    递归将 MATLAB 的 struct 和 cell 转换为 Python 的 dict 和 list。
    自动处理“参差不齐”的数组（即不同维度的矩阵混在一起的情况），防止报错。
    """
    # 1. 处理 MATLAB 结构体 (struct) -> 字典 (dict)
    if isinstance(mat_obj, sio.matlab.mio5_params.mat_struct):
        return {name: mat_obj_to_dict(mat_obj.__dict__[name]) for name in mat_obj._fieldnames}

    # 2. 处理 NumPy 数组
    elif isinstance(mat_obj, np.ndarray):
        # 如果是对象数组 (Object Array)，通常对应 MATLAB 的 Cell Array
        if mat_obj.dtype == 'object' and not isinstance(mat_obj, (str, bytes)):
            # 递归转换列表中的每个元素
            data = [mat_obj_to_dict(elem) for elem in mat_obj]

            # 【关键步骤】尝试转回 numpy 数组
            # 如果里面元素形状不一致（比如 ModCov），np.array() 会失败
            # 这时我们就捕获异常，直接返回 Python List，这样最安全！
            try:
                return np.array(data)
            except ValueError:
                # 形状不统一，返回列表
                return data
        else:
            return mat_obj
    else:
        return mat_obj


def convert():
    print("🚀 开始转换 MATLAB 数据...")

    # 检查文件是否存在
    files = ['Plan.mat', 'Block.mat', 'Params.mat']
    for f in files:
        if not os.path.exists(f):
            print(f"❌ 错误：找不到文件 {f}，请确保它和脚本在同一目录下。")
            return

    try:
        # 1. 加载 MATLAB 文件
        # squeeze_me=True: 自动去除多余的维度 (例如 [[1]] -> 1)
        # struct_as_record=False: 让结构体作为对象加载，便于递归处理
        print("📥 正在读取 .mat 文件...")
        plan_raw = sio.loadmat('Plan.mat', squeeze_me=True, struct_as_record=False)
        block_raw = sio.loadmat('Block.mat', squeeze_me=True, struct_as_record=False)
        params_raw = sio.loadmat('Params.mat', squeeze_me=True, struct_as_record=False)

        # 2. 清洗并转换为 Python 对象
        print("cw 正在清洗数据结构...")
        Plan = mat_obj_to_dict(plan_raw['Plan'])
        Block = mat_obj_to_dict(block_raw['Block'])
        Params = mat_obj_to_dict(params_raw['Params'])

        # 3. 针对性修复特定字段（确保类型正确）

        # 修复 Zone_main：必须是整数类型，否则无法作为索引
        if hasattr(Block['Zone_main'], 'astype'):
            Block['Zone_main'] = Block['Zone_main'].astype(int)

        # 修复 ModCov：确保它是列表（因为它是不规则的）
        if isinstance(Block['ModCov'], np.ndarray):
            Block['ModCov'] = Block['ModCov'].tolist()

        # 修复 Water 数据：确保是列表
        if 'Water' in Block:
            if 'coordinate' in Block['Water'] and isinstance(Block['Water']['coordinate'], np.ndarray):
                if Block['Water']['coordinate'].dtype == 'object':
                    Block['Water']['coordinate'] = Block['Water']['coordinate'].tolist()
            if 'V' in Block['Water'] and isinstance(Block['Water']['V'], np.ndarray):
                if Block['Water']['V'].dtype == 'object':
                    Block['Water']['V'] = Block['Water']['V'].tolist()

        # 4. 打包数据
        data_package = {
            'Plan': Plan,
            'Block': Block,
            'Params': Params
        }

        # 5. 保存为 Python 原生二进制文件 (.pkl)
        output_name = 'AQMOPO_Data.pkl'
        print(f"💾 正在保存为 {output_name} ...")

        with open(output_name, 'wb') as f:
            pickle.dump(data_package, f)

        print("-" * 30)
        print(f"✅ 转换成功！")
        print(f"✅ 已生成文件: {output_name}")
        print("-" * 30)

    except Exception as e:
        print(f"❌ 转换过程中发生错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    convert()