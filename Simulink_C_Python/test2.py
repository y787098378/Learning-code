import ctypes
import os
from pathlib import Path
from ctypes.util import find_library

# === 配置区 ===
MATLAB_ROOT = "/usr/local/MATLAB/R2024b"
LIB_PATH = Path("/home/shuoxing/mytest/mytest_ert_rtw/build/libmytest.so")

# === 严格匹配Simulink生成的数据结构 ===
class ExtU_mytest_T(ctypes.Structure):
    _fields_ = [
        ("In1", ctypes.c_double),  # 输入1
        ("In2", ctypes.c_double),  # 输入2
        ("In3", ctypes.c_double)   # 输入3
    ]

class ExtY_mytest_T(ctypes.Structure):
    _fields_ = [
        ("Out1", ctypes.c_double * 3)  # 3个输出
    ]

class X_mytest_T(ctypes.Structure):
    _fields_ = [
        ("Integrator_CSTATE", ctypes.c_double),  # 积分器状态
        # 可根据实际模型添加其他状态变量
    ]

# === 高级符号查找器 ===
class SymbolFinder:
    def __init__(self, lib):
        self.lib = lib
        self._dlsym = ctypes.CDLL(None).dlsym
        self._dlsym.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self._dlsym.restype = ctypes.c_void_p
        
    def find_symbol(self, name_patterns, struct_type):
        """查找符号并转换为指定结构体指针"""
        for name in name_patterns:
            try:
                addr = self._dlsym(self.lib._handle, name.encode())
                if addr:
                    print(f"✅ 找到符号 {name} 地址: 0x{addr:x}")
                    return ctypes.cast(addr, ctypes.POINTER(struct_type))
            except Exception as e:
                print(f"⚠️ 查找 {name} 时出错: {str(e)}")
        return None

# === 增强版动态库加载 ===
def load_library():
    """安全加载动态库并解析关键符号"""
    os.environ['LD_LIBRARY_PATH'] = f"{MATLAB_ROOT}/bin/glnxa64:{os.environ.get('LD_LIBRARY_PATH', '')}"
    
    try:
        # 加载动态库
        lib = ctypes.CDLL(str(LIB_PATH))
        finder = SymbolFinder(lib)
        
        # 定义函数原型
        for func in ['mytest_initialize', 'mytest_step', 'mytest_terminate']:
            if hasattr(lib, func):
                getattr(lib, func).argtypes = []
                getattr(lib, func).restype = None
        
        # 查找关键符号（支持多种命名约定）
        lib.mytest_U = finder.find_symbol(
            ['rtU', '_rtU', 'mytest_U', '_mytest_U'], 
            ExtU_mytest_T)
        
        lib.mytest_Y = finder.find_symbol(
            ['rtY', '_rtY', 'mytest_Y', '_mytest_Y'],
            ExtY_mytest_T)
        
        lib.mytest_X = finder.find_symbol(
            ['rtX', '_rtX', 'mytest_X', 'X', '_X', 'Integrator_CSTATE'],
            X_mytest_T)
        
        if not all([lib.mytest_U, lib.mytest_Y]):
            print("❌ 缺少必要的输入/输出符号")
            return None
            
        print("✅ 库加载和符号解析完成")
        return lib
        
    except Exception as e:
        print(f"❌ 库加载失败: {str(e)}")
        return None

# === 状态监控迭代器 ===
def run_model_with_monitoring(steps=100):
    """运行模型并监控状态变量"""
    lib = load_library()
    if not lib:
        return
    
    try:
        # 初始化模型
        lib.mytest_initialize()
        print("✅ 模型初始化成功")
        
        # 设置初始输入
        lib.mytest_U.contents.In1 = 1.0
        lib.mytest_U.contents.In2 = 2.0
        lib.mytest_U.contents.In3 = 3.0
        
        # 运行迭代
        for step in range(steps):
            lib.mytest_step()
            
            # 每10步打印状态
            if step % 10 == 0 or step == steps-1:
                output = list(lib.mytest_Y.contents.Out1)
                state = lib.mytest_X.contents.Integrator_CSTATE if lib.mytest_X else float('nan')
                
                print(f"Step {step:4d}: Out=[{output[0]:.2f}, {output[1]:.2f}, {output[2]:.2f}] "
                      f"State={state:.4f}")
        
        # 打印最终状态
        if lib.mytest_X:
            print(f"\n🔍 积分器最终状态: {lib.mytest_X.contents.Integrator_CSTATE:.6f}")
            
    except Exception as e:
        print(f"❌ 运行时错误: {str(e)}")
    finally:
        if hasattr(lib, 'mytest_terminate'):
            lib.mytest_terminate()

if __name__ == "__main__":
    run_model_with_monitoring(steps=10000)