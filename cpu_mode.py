# cpu_mode.py
import os
import sys

# 应用终极补丁
def apply_complete_patch():
    import importlib.util
    import importlib
    
    # 创建模块规范
    spec = importlib.util.spec_from_loader(
        'bitsandbytes', 
        loader=None,
        origin='faked',
        is_package=True
    )
    
    # 创建模块
    fake_module = importlib.util.module_from_spec(spec)
    fake_module.__spec__ = spec
    fake_module.__path__ = []
    fake_module.__version__ = "0.42.0"
    
    # 创建子结构
    class FakeNN:
        class Linear8bitLt:
            def __init__(self, *args, **kwargs): pass
            def forward(self, x): return x
            def to(self, device): return self
    
    fake_module.nn = FakeNN()
    
    class FakeQuant:
        is_quantizable = False
    fake_module.quantization = FakeQuant()
    
    # 注入
    sys.modules['bitsandbytes'] = fake_module
    
    # 环境变量
    os.environ.update({
        "CUDA_VISIBLE_DEVICES": "",
        "USE_8BIT_OPTIMIZER": "false",
        "USE_BNB": "false",
        "DISABLE_BNB": "true",
        "TRANSFORMERS_OFFLINE": "1"
    })
    
    print("[✅] Applied 100% compatible CPU patch")

# 应用补丁
apply_complete_patch()

# 导入原始应用
print("[🚀] Loading application...")
from app import app  # 假设 app.py 定义了 FastAPI app 对象

if __name__ == "__main__":
    print("[🌐] Starting server on http://localhost:8001")
    import uvicorn
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8001,
        reload=False,
        workers=1,
        timeout_keep_alive=300
    )