"""
简化的随机森林单样本预测器
专门用于在其他脚本中调用进行单样本预测
"""

import pandas as pd
import numpy as np
import joblib


class SimplePredictor:
    """简化的预测器类"""

    def __init__(self, model_path='random_forest_complete.pkl'):
        """初始化预测器"""
        self.model = None
        self.feature_columns = None
        self.fill_values = None
        self.load_model(model_path)

    def load_model(self, model_path):
        """加载模型"""
        try:
            model_info = joblib.load(model_path)
            self.model = model_info['model']
            self.feature_columns = model_info['feature_columns']
            self.fill_values = model_info['fill_values']
            print(f" 模型加载成功")
            return True
        except Exception as e:
            print(f" 模型加载失败: {e}")
            return False

    def predict(self, hypoglycemic_agents, fasting_c_peptide, hba1c, glycated_albumin, hypoglycemia):
        """
        预测单个样本

        Parameters:
        hypoglycemic_agents: int, 降糖药物类型 (1-4)
        fasting_c_peptide: float, 空腹C肽 (nmol/L)
        hba1c: float, 糖化血红蛋白 (%)
        glycated_albumin: float, 糖化白蛋白 (%)
        hypoglycemia: int, 低血糖 (0=否, 1=是)

        Returns:
        float: csii预测值
        """
        if self.model is None:
            print("❌ 模型未加载")
            return None

        # 组织输入数据
        sample_data = [hypoglycemic_agents, fasting_c_peptide, hba1c, glycated_albumin, hypoglycemia]

        # 转换为DataFrame
        sample_df = pd.DataFrame([sample_data], columns=self.feature_columns)

        # 预测
        prediction = self.model.predict(sample_df)[0]

        return prediction

    def predict_with_dict(self, data_dict):
        """
        使用字典进行预测

        Parameters:
        data_dict: dict, 包含特征名和值的字典

        Returns:
        float: 预测值
        """
        if self.model is None:
            print("❌ 模型未加载")
            return None

        # 按照特征列顺序提取值
        sample_data = []
        for col in self.feature_columns:
            if col in data_dict:
                sample_data.append(data_dict[col])
            else:
                print(f"❌ 缺少特征: {col}")
                return None

        # 转换为DataFrame
        sample_df = pd.DataFrame([sample_data], columns=self.feature_columns)

        # 预测
        prediction = self.model.predict(sample_df)[0]

        return prediction


# 全局预测器实例（懒加载）
_global_predictor = None


def get_predictor(model_path='random_forest_complete.pkl'):
    """获取全局预测器实例"""
    global _global_predictor
    if _global_predictor is None:
        _global_predictor = SimplePredictor(model_path)
    return _global_predictor


def predict(hypoglycemic_agents, fasting_c_peptide, hba1c, glycated_albumin, hypoglycemia,
            model_path='random_forest_complete.pkl'):
    """
    便捷预测函数

    Parameters:
    hypoglycemic_agents: int, 降糖药物类型 (1-4)
    fasting_c_peptide: float, 空腹C肽 (nmol/L)
    hba1c: float, 糖化血红蛋白 (%)
    glycated_albumin: float, 糖化白蛋白 (%)
    hypoglycemia: int, 低血糖 (0=否, 1=是)
    model_path: str, 模型文件路径

    Returns:
    float: csii预测值
    """
    predictor = get_predictor(model_path)
    return predictor.predict(hypoglycemic_agents, fasting_c_peptide, hba1c, glycated_albumin, hypoglycemia)


def predict_dict(data_dict, model_path='random_forest_complete.pkl'):
    """
    使用字典进行预测

    Parameters:
    data_dict: dict, 特征字典
    model_path: str, 模型文件路径

    Returns:
    float: 预测值
    """
    predictor = get_predictor(model_path)
    return predictor.predict_with_dict(data_dict)


# 测试函数
def test_prediction():
    """测试预测功能"""
    print("🧪 测试预测功能")

    # 测试样本（来自test.csv）
    test_cases = [
        (1, 0.65, 11.4, 29.6, 0, 24.192),
        (3, 0.8, 8.0, 19.6, 0, 15.308),
        (2, 1.41, 17.8, 32.7, 0, 20.8),
        (4, 0.13, 9.2, 26.5, 0, 19.178),
    ]

    print(f"{'序号':<4} {'预测值':<8} {'真实值':<8} {'误差':<8}")
    print("-" * 32)

    for i, (*features, true_val) in enumerate(test_cases, 1):
        pred_val = predict(*features)
        if pred_val is not None:
            error = abs(pred_val - true_val)
            print(f"{i:<4} {pred_val:<8.3f} {true_val:<8.3f} {error:<8.3f}")


if __name__ == "__main__":
    # 运行测试
    test_prediction()