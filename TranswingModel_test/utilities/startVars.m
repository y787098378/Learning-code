%load data
load data\codedata.mat

%伪逆矩阵求解四旋翼分配
k_f=5*10^-6;
k_m=4*10^-7;%rpm^2
lx=0.55;
ly=0.45;
%FM=Mxn^2
M=[k_f     k_f    k_f     k_f;
   -k_f*ly k_f*ly k_f*ly -k_f*ly;
   k_f*lx -k_f*lx k_f*lx -k_f*lx;
   k_m     k_m    k_m     k_m;];
M=pinv(M);%求解转速
%open_system("Transwing.slx")
open_system("Quadcopter_controller.slx")