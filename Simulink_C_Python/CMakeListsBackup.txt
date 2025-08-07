#----------------note----------------
#需要删除ert_main.c测试文件

cmake_minimum_required(VERSION 3.12)
project(mytest_grt_rtw VERSION 1.0.0 LANGUAGES C)

# # 完全禁用编译器检测功能（彻底解决问题） 重复main
# set(CMAKE_C_COMPILER_ID_RUN TRUE)
# set(CMAKE_C_COMPILER_FORCED TRUE)

# 设置MATLAB路径
set(MATLAB_ROOT "/usr/local/MATLAB/R2024b")
set(MATLAB_LIB_DIR "${MATLAB_ROOT}/bin/glnxa64") # 库文件目录

# 包含路径
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${MATLAB_ROOT}/extern/include
    ${MATLAB_ROOT}/simulink/include
    ${MATLAB_ROOT}/rtw/c/src
)

# 链接目录
link_directories(${MATLAB_LIB_DIR})

# 源文件
file(GLOB_RECURSE MATH_LIB_SRC "*.c" "tmwinternal/*.c" "!ert_main.c")
# 创建共享库
add_library(math SHARED ${MATH_LIB_SRC})

# 链接库（使用完整路径更可靠）
target_link_libraries(math PRIVATE
    ${MATLAB_LIB_DIR}/libmwmathutil.so
    ${MATLAB_LIB_DIR}/libmx.so
    ${MATLAB_LIB_DIR}/libmex.so
    ${MATLAB_LIB_DIR}/libut.so
    pthread
)


# 设置库输出名称和版本
set_target_properties(math PROPERTIES
    OUTPUT_NAME "mytest"
    VERSION ${PROJECT_VERSION}
    SOVERSION 1
)

# 链接MATLAB必需的库
target_link_libraries(math PRIVATE
    mwmathutil      # MATLAB数学库
    mx              # MATLAB数据数组库
    mex             # MATLAB执行库
    ut              # MATLAB工具库
    pthread         # POSIX线程库
)

# 编译选项配置
target_compile_options(math PRIVATE
    -Wall
    -Wextra
    -O2
    -fPIC           # 位置无关代码（必须用于共享库）
)

# 安装配置
install(TARGETS math
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    PUBLIC_HEADER DESTINATION include
)

# 单元测试支持（可选）
enable_testing()
add_test(NAME math_test COMMAND math_test)