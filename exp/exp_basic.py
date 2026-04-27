import os
import torch
import importlib

class Exp_Basic(object):
    def __init__(self, args):
        self.args = args
        self.model_dict = {}
        
        # 自动加载 models 文件夹下的所有模型文件
        # Automatically load all model files from the models directory
        models_dir = './models'
        
        # 获取当前运行脚本所在目录的相对 models 路径，通常假设运行在项目根目录
        if not os.path.exists(models_dir):
            # Fallback handling if running from a different directory
            print(f"Warning: {models_dir} not found. Ensure you are running from the project root.")

        for filename in os.listdir(models_dir):
            # 筛选 .py 文件并排除 __init__.py 和 __pycache__
            if filename.endswith('.py') and not filename.startswith('__'):
                model_name = filename[:-3] # 移除 .py 后缀
                try:
                    # 动态导入模块: models.ModelName
                    module = importlib.import_module(f'models.{model_name}')
                    self.model_dict[model_name] = module
                except ImportError as e:
                    # 如果是用户指定要使用的模型加载失败，则报错
                    if args.model == model_name:
                        print(f"Error: Failed to load selected model '{model_name}'.")
                        if model_name == 'Mamba':
                            print('Please make sure you have successfully installed mamba_ssm')
                        raise e
                    # 对于其他未使用的模型加载失败（如缺少特定库），可以选择跳过或打印警告
                    # print(f"Debug: Skipped loading {model_name} due to missing dependencies.")
                    pass
        
        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)

    def _build_model(self):
        raise NotImplementedError
        return None

    def _acquire_device(self):
        if self.args.use_gpu and self.args.gpu_type == 'cuda':
            os.environ["CUDA_VISIBLE_DEVICES"] = str(
                self.args.gpu) if not self.args.use_multi_gpu else self.args.devices
            device = torch.device('cuda:{}'.format(self.args.gpu))
            print('Use GPU: cuda:{}'.format(self.args.gpu))
        elif self.args.use_gpu and self.args.gpu_type == 'mps':
            device = torch.device('mps')
            print('Use GPU: mps')
        else:
            device = torch.device('cpu')
            print('Use CPU')
        return device

    def _get_data(self):
        pass

    def vali(self):
        pass

    def train(self):
        pass

    def test(self):
        pass
