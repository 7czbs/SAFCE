S = load('D:\Code\matlab\FCALOP\overlap_data\outer_clothing_a_cardigan/input.mat', '-mat', 'X', 'W');

% ==== 1) 准备超参数 ====
k = 2;              % 最终类别数量
options = struct();
options.alpha        = 10000;  % 正则系数
options.maxIter      = 200;         % 最大迭代次数
options.minIter      = 30;
options.error        = 1e-5;       % 收敛阈值
options.nRepeat      = 10;
options.meanFitRatio = 0.1;
options.WeightType   = [];
options.NormW        = 0;
% options.Converge     = 1;

% Python 的 random_state=42 —— 在 MATLAB 里设随机种子（可选）
rng(42);

% ==== 2) 调用 GNMF ====
[U_final, V_final, nIter_final, objhistory_final] = GNMF(S.X, k, S.W, options);
