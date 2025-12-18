S = load('D:\Code\matlab\FCALOP\overlap_data\sleeve_length\input.mat', '-mat', 'X', 'W');

% ==== 1) 准备超参数 ====
k = 3;              % 最终类别数量
options = struct();
options.alpha        = 0.5;  % 正则系数
options.maxIter      = 200;         % 最大迭代次数
options.minIter      = 30;
options.error        = 1e-5;       % 收敛阈值
options.nRepeat      = 10;
options.meanFitRatio = 0.1;
options.WeightType   = [];
options.NormW        = 0;
% options.Converge     = 1;

rng(42);

% ==== 2) 调用 GNMF ====
[U_final, V_final, nIter_final, objhistory_final] = GNMF(S.X, k, S.W, options);

load('D:\Code\matlab\FCALOP\overlap_weight_exp\data\sleeve_length\y_truth.mat');
Y = double(Y(:));
[~, idx] = max(V_final, [], 2);
label = bestMap(Y, idx);
acc = mean(Y == label);

