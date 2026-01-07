import json
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
from tsfresh import extract_features, select_features
from tsfresh.feature_extraction import MinimalFCParameters
from tsfresh.feature_selection.relevance import calculate_relevance_table
from tsfresh.utilities.dataframe_functions import impute
from datetime import datetime
import os
import time
import random
from sklearn.utils import check_array

# 设置日志级别,不显示oneDNN加速
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# 支持中文显示
plt.rcParams['font.sans-serif'] = ['SimSun', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def safe_r2_score(y_true, y_pred):
    """安全计算R²分数，处理特殊情况"""
    y_true = check_array(y_true, ensure_2d=False)
    y_pred = check_array(y_pred, ensure_2d=False)

    # 检查数据是否有效
    if len(y_true) < 2:
        return None
    if np.all(y_true == y_true[0]) or np.all(y_pred == y_pred[0]):
        return None

    try:
        return r2_score(y_true, y_pred)
    except:
        return None


def load_json_data(json_data):
    """从JSON数据加载并转换为DataFrame"""
    # 从JSON中提取数据
    measurements = json_data["measurements"]

    # 转换为DataFrame
    df = pd.DataFrame(measurements)

    # 转换时间列为datetime类型
    df["时间"] = pd.to_datetime(df["时间"])

    # 关键修复：按时间排序并去重
    df = df.sort_values("时间")
    df = df.drop_duplicates(subset=["时间"], keep='first')

    print(f"✅ 已加载JSON数据: {json_data['data_source']}")
    print(f"🔢 数据范围: {json_data['time_range'][0]} 至 {json_data['time_range'][1]}")
    print(f"📊 数据条目数: {len(df)}")

    return df


def set_random_seed(seed=42):
    """设置所有相关库的随机种子以确保结果可复现"""
    # Python随机种子
    random.seed(seed)
    # NumPy随机种子
    np.random.seed(seed)
    # TensorFlow随机种子
    tf.random.set_seed(seed)
    # 设置CUDA环境变量
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"🔒 设置随机种子: {seed}")


def main(
        json_data,
        look_back=3,
        epochs=20,
        batch_size=32,
        train_ratio=0.8,
        gru_units=(50, 30),
        result_dir="result/GRU_1112",
        seed=42
):
    """GRU 模型训练与评估（支持JSON数据输入）"""
    # 计时器
    total_start = time.time()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 设置随机种子
    set_random_seed(seed)

    # 创建时间戳命名的子目录
    result_subdir = os.path.join(result_dir, timestamp)
    os.makedirs(result_subdir, exist_ok=True)
    print(f"📂 结果将保存在: {result_subdir}")

    print(f"🔧 当前参数: look_back={look_back}, epochs={epochs}, batch_size={batch_size}, "
          f"GRU units={gru_units}, train_ratio={train_ratio}, seed={seed}")

    # 1. 从JSON加载数据
    print("📥 正在从JSON加载数据...")
    data = load_json_data(json_data)

    # 2. 数据预处理
    print("🔄 正在准备时间序列数据...")
    df_long = data.melt(id_vars="时间", var_name="site", value_name="value")

    # 关键修复：处理NaN值
    print("🧹 正在清理数据中的NaN值...")
    df_long['value'] = df_long['value'].ffill().bfill().fillna(0)

    df_tsfresh = df_long.rename(columns={"时间": "id", "site": "kind"})

    # 修复：确保id列是字符串类型以便匹配
    df_tsfresh['id'] = df_tsfresh['id'].astype(str)

     # 3. tsfresh 特征提取
    print("🔍 正在提取时间序列特征...")

    # 修复时间点格式问题：确保使用ISO格式的时间字符串
    df_tsfresh['id'] = pd.to_datetime(df_tsfresh['id']).dt.strftime("%Y-%m-%d %H:%M:%S")


    extracted_features = extract_features(
        df_tsfresh,
        column_id="id",  # 使用格式化后的时间字符串
        column_kind="kind",
        column_value="value",
        default_fc_parameters=MinimalFCParameters(),
        n_jobs=0
        )
    print(f"✅ 已提取特征矩阵形状: {extracted_features.shape}")

    # 4. 特征筛选 - 修复维度匹配问题
    print("📊 正在进行特征相关性筛选...")
    impute(extracted_features)

    # 获取唯一时间点并排序（使用ISO格式）
    unique_times = pd.to_datetime(data["时间"]).unique()
    unique_times = np.sort(unique_times)

    # 构造有效时间范围（跳过look_back个初始点）
    valid_times = unique_times[look_back:]

    # 转换为ISO格式字符串以匹配特征矩阵索引 - 修复datetime64转换问题
    valid_times_str = [pd.Timestamp(t).strftime("%Y-%m-%d %H:%M:%S") for t in valid_times]

    # 构造目标变量序列（使用ISO格式索引）
    target_series = data.set_index("时间")["寸滩"]
    target_series.index = pd.to_datetime(target_series.index).strftime("%Y-%m-%d %H:%M:%S")

    # 确保我们有匹配的目标值
    y_for_selection = target_series.loc[valid_times_str]

    # 确保特征矩阵索引正确
    extracted_features = extracted_features.sort_index()

    # 检查索引匹配
    missing_indices = [t for t in valid_times_str if t not in extracted_features.index]
    if missing_indices:
        print(f"⚠️  警告: {len(missing_indices)}个有效时间点在特征矩阵中缺失")
        print(f"  示例缺失时间点: {missing_indices[:3]}")

        # 创建仅包含有效时间点的特征子集
        valid_features = extracted_features.loc[
            extracted_features.index.intersection(valid_times_str)
        ]

        print(f"  实际可用的时间点数量: {len(valid_features)}")

        if len(valid_features) > 0:
            # 确保目标序列与特征矩阵匹配
            y_for_selection = y_for_selection.loc[valid_features.index]

            # 执行特征选择
            selected_features = select_features(valid_features, y_for_selection)
            relevance_table = calculate_relevance_table(valid_features, y_for_selection)
            relevance_table.sort_values("p_value", inplace=True)

            print(f"原始特征数: {extracted_features.shape[1]}")
            print(f"保留特征数: {selected_features.shape[1]}")
            print("\n👉 前10个最显著特征:")
            for _, row in relevance_table.head(10).iterrows():
                print(f"  {row['feature']} (p={row['p_value']:.6f}, 相关: {row['relevant']})")

            X = selected_features.copy()
        else:
            print("❌ 错误: 没有可用的时间点进行特征选择")
            X = extracted_features.copy()
            relevance_table = pd.DataFrame()
    else:
        # 所有时间点都可用的情况
        selected_features = select_features(extracted_features.loc[valid_times_str], y_for_selection)
        relevance_table = calculate_relevance_table(extracted_features.loc[valid_times_str], y_for_selection)
        relevance_table.sort_values("p_value", inplace=True)
        X = selected_features.copy()

    # 如果特征选择失败，使用所有特征
    if 'X' not in locals():
        print("⚠️  警告: 特征选择失败，使用所有特征")
        X = extracted_features.copy()
        relevance_table = pd.DataFrame()


    # 5. 标准化
    print("📈 正在标准化数据...")
    feature_scaler = MinMaxScaler()
    target_scaler = MinMaxScaler()

    X_scaled = feature_scaler.fit_transform(X)
    # 修复：使用特征选择阶段的目标变量
    y = y_for_selection.values.reshape(-1, 1)  # 转换为适合缩放的二维数组
    y_scaled = target_scaler.fit_transform(y)

    # 6. 构造时序样本
    print("🔄 正在构造时序样本...")
    X_lstm, y_lstm = [], []
    for i in range(look_back, len(X_scaled)):
        X_lstm.append(X_scaled[i - look_back:i])
        y_lstm.append(y_scaled[i])

    if len(X_lstm) == 0:
        print("❌ 错误: 无法创建任何样本，请增加数据量或减少look_back参数")
        return {
            'timestamp': timestamp,
            'result_dir': result_subdir,
            'error': "无法创建样本，数据不足"
        }

    X_lstm = np.array(X_lstm)
    y_lstm = np.array(y_lstm)

    # 7. 划分数据集
    train_size = int(train_ratio * len(X_lstm))
    X_train, X_test = X_lstm[:train_size], X_lstm[train_size:]
    y_train, y_test = y_lstm[:train_size], y_lstm[train_size:]
    print(f"✅ 训练样本数: {len(X_train)} | 测试样本数: {len(X_test)}")

    # 8. 构建 GRU 模型
    print("🧠 正在构建 GRU 模型...")
    model = Sequential([
        GRU(gru_units[0], return_sequences=True, input_shape=(look_back, X_lstm.shape[2])),
        GRU(gru_units[1]),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")
    model.summary()

    # 9. 训练
    print("🚀 开始训练...")
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_test, y_test) if len(X_test) > 0 else None,
        verbose=1
    )

    # 10. 预测与评估
    print("📊 正在进行预测与评估...")

    y_train_pred = model.predict(X_train) if len(X_train) > 0 else np.array([])
    y_test_pred = model.predict(X_test) if len(X_test) > 0 else np.array([])

    # 逆标准化
    y_train_true_inv = target_scaler.inverse_transform(y_train) if len(y_train) > 0 else np.array([])
    y_test_true_inv = target_scaler.inverse_transform(y_test) if len(y_test) > 0 else np.array([])
    y_train_pred_inv = target_scaler.inverse_transform(y_train_pred) if len(y_train_pred) > 0 else np.array([])
    y_test_pred_inv = target_scaler.inverse_transform(y_test_pred) if len(y_test_pred) > 0 else np.array([])

    # 计算训练集指标
    if len(y_train_true_inv) > 0 and len(y_train_pred_inv) > 0:
        train_mse = mean_squared_error(y_train_true_inv, y_train_pred_inv)
        train_mae = mean_absolute_error(y_train_true_inv, y_train_pred_inv)
        train_r2 = safe_r2_score(y_train_true_inv, y_train_pred_inv)
    else:
        train_mse = train_mae = train_r2 = None

    # 计算测试集指标
    if len(y_test_true_inv) > 0 and len(y_test_pred_inv) > 0:
        test_mse = mean_squared_error(y_test_true_inv, y_test_pred_inv)
        test_mae = mean_absolute_error(y_test_true_inv, y_test_pred_inv)
        test_r2 = safe_r2_score(y_test_true_inv, y_test_pred_inv)
    else:
        test_mse = test_mae = test_r2 = None

    # 输出评估结果
    print("\n✅ 模型评估结果:")
    if train_mse is not None:
        print(
            f"训练集 MSE: {train_mse:.4f} | MAE: {train_mae:.4f} | R²: {train_r2 if train_r2 is not None else '无法计算'}")
    if test_mse is not None:
        print(
            f"测试集 MSE:  {test_mse:.4f}  | MAE:  {test_mae:.4f}  | R²:  {test_r2 if test_r2 is not None else '无法计算'}")

    if train_mse is not None and test_mse is not None:
        if test_mse > 1.5 * train_mse:
            print("⚠️  模型可能存在过拟合")
        else:
            print("✅ 模型泛化能力良好")

    # 11. 保存结果
    report_path = os.path.join(result_subdir, f"gru_report_{timestamp}.txt")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("GRU 模型水文流量预测报告\n")
        f.write("=" * 60 + "\n")
        f.write(f"数据来源: {json_data['data_source']}\n")
        f.write(f"时间范围: {json_data['time_range'][0]} 至 {json_data['time_range'][1]}\n")
        f.write(f"运行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"参数配置:\n")
        f.write(f"  look_back = {look_back}\n")
        f.write(f"  epochs = {epochs}\n")
        f.write(f"  batch_size = {batch_size}\n")
        f.write(f"  train_ratio = {train_ratio}\n")
        f.write(f"  GRU units = {gru_units}\n")
        f.write(f"  random seed = {seed}\极\n")
        f.write(f"数据集: {len(X_lstm)} 个样本\n")
        f.write(f"特征数: {X.shape[1]}\n\n")
        f.write("📊 评估指标:\n")
        if train_mse is not None:
            f.write(f"  训练集 MSE: {train_mse:.4f}\n")
            f.write(f"  训练集 MAE: {train_mae:.4f}\n")
            f.write(f"  训练集 R²:  {train_r2 if train_r2 is not None else '无法计算'}\n")
        if test_mse is not None:
            f.write(f"  测试集 MSE:  {test_mse:.4f}\n")
            f.write(f"  测试集 MAE:  {test_mae:.4f}\n")
            f.write(f"  测试集 R²:   {test_r2 if test_r2 is not None else '无法计算'}\n")
        f.write(f"\n⏱ 总耗时: {time.time() - total_start:.2f} 秒\n")
    print(f"📝 报告已保存至: {report_path}")

    # 特征重要性
    if not relevance_table.empty:
        relevance_path = os.path.join(result_subdir, f"gru_relevance_{timestamp}.csv")
        relevance_table.to_csv(relevance_path, index=False, encoding='utf-8-sig')
        print(f"🔧 特征重要性表已保存至: {relevance_path}")

    # 可视化
    if len(y_train_true_inv) > 0 or len(y_test_true_inv) > 0:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # 损失曲线
        if 'loss' in history.history:
            axes[0, 0].plot(history.history['loss'], label='训练损失')
            if 'val_loss' in history.history:
                axes[0, 0].plot(history.history['val_loss'], label='验证损失')
            axes[0, 0].set_title('损失曲线')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('MSE')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
        else:
            axes[0, 0].axis('off')

        # 训练集预测
        if len(y_train_true_inv) > 0 and len(y_train_pred_inv) > 0:
            axes[0, 1].plot(y_train_true_inv, label='真实值', alpha=0.7)
            axes[0, 1].plot(y_train_pred_inv, label='预测值', alpha=0.7)
            axes[0, 1].set_title('训练集预测')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)
        else:
            axes[0, 1].axis('off')

        # 测试集预测
        if len(y_test_true_inv) > 0 and len(y_test_pred_inv) > 0:
            axes[1, 0].plot(y_test_true_inv, label='真实值', alpha=0.7)
            axes[1, 0].plot(y_test_pred_inv, label='预测值', alpha=0.7)
            axes[1, 0].set_title('测试极预测')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
        else:
            axes[1, 0].axis('off')

        # 整体预测效果
        if len(y_train_true_inv) > 0 or len(y_test_true_inv) > 0:
            y_true_all = np.concatenate([y_train_true_inv, y_test_true_inv]) if len(y_train_true_inv) > 0 and len(
                y_test_true_inv) > 0 else y_train_true_inv if len(y_train_true_inv) > 0 else y_test_true_inv
            y_pred_all = np.concatenate([y_train_pred_inv, y_test_pred_inv]) if len(y_train_pred_inv) > 0 and len(
                y_test_pred_inv) > 0 else y_train_pred_inv if len(y_train_pred_inv) > 0 else y_test_pred_inv

            if len(y_true_all) > 0 and len(y_pred_all) > 0:
                axes[1, 1].plot(y_true_all, label='真实值', alpha=0.7)
                axes[1, 1].plot(y_pred_all, label='预测值', linestyle='--', alpha=0.7)
                axes[1, 1].set_title('整体预测效果')
                axes[1, 1].legend()
                axes[1, 1].grid(True, alpha=0.3)
            else:
                axes[1, 1].axis('off')
        else:
            axes[1, 1].axis('off')

        plt.tight_layout()
        plt.suptitle("GRU 模型综合可视化", fontsize=16, y=0.98)
        plt.subplots_adjust(top=0.93)

        plot_path = os.path.join(result_subdir, f"gru_plot_{timestamp}.png")
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"📊 可视化图像已保存至: {plot_path}")

        plt.show()
        plt.close(fig)

    print(f"🎉 所有任务完成，总耗时: {time.time() - total_start:.2f} 秒")

    return {
        'timestamp': timestamp,
        'result_dir': result_subdir,
        'test_mse': test_mse,
        'test_mae': test_mae,
        'test_r2': test_r2,
        'total_time': time.time() - total_start
    }


if __name__ == '__main__':
    # 从文件中加载JSON数据
    json_file_path = "./data/output.json"

    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            json_data = json.load(f)
        print(f"✅ 已成功加载JSON文件: {json_file_path}")
    except FileNotFoundError:
        print(f"❌ 错误: 文件 {json_file_path} 未找到")
        exit(1)
    except json.JSONDecodeError:
        print(f"❌ 错误: 文件 {json_file_path} 不是有效的JSON格式")
        exit(1)
    except Exception as e:
        print(f"❌ 加载JSON文件时出错: {str(e)}")
        exit(1)

    # 使用提供的JSON数据运行
    print("\n🔵 开始运行GRU模型...")
    result = main(
        json_data=json_data,
        look_back=3,
        epochs=100,  # 增加训练轮数以获得更好的结果
        batch_size=64,
        gru_units=(64, 32),
        seed=42
    )

    # 打印结果
    print("\n📋 运行结果摘要:")
    print(f"  时间戳: {result['timestamp']}")
    print(f"  结果目录: {result['result_dir']}")
    if result.get('test_mse') is not None:
        print(f"  测试集 MSE: {result['test_mse']:.4f}")
        print(f"  测试集 MAE: {result['test_mae']:.4f}")
        # 安全处理R²值的打印
        if result['test_r2'] is None or np.isnan(result['test_r2']):
            print("  测试集 R²: 无法计算")
        else:
            print(f"  测试集 R²: {result['test_r2']:.4f}")
    print(f"  总耗时: {result['total_time']:.2f}秒")