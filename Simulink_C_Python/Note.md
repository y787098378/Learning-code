![alt text](doc/image.png)
需要事先删除 ertmain.c 文件(该文件为默认生成的文件，测试代码)
进入Simulink模型目录下，执行以下命令
cmake -B build
cmake --build build
nm -D 命令解释
nm -D libmytest.so
这个命令用于查看动态库 (.so) 中导出的符号表，帮助你确定全局变量和函数的名称及类型。具体参数解释如下：
**数值积分有异常值，暂时忽略**
