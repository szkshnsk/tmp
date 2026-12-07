function [X, prop_censored] = get_FD_from_rp(rp, fd_thr, R)
T  = size(rp,1);
dR = [zeros(1,6); diff(rp)];
dR(:,4:6) = dR(:,4:6) * R;     % 回転[rad]→mm 相当
FD = sum(abs(dR),2);           % Power型 FD

% しきい値超えフレームを前後に拡張
mask = false(T,1);
idx  = find(FD > fd_thr);
for k = 1:numel(idx)
    s = max(1,idx(k));
    e = min(T,idx(k));
    mask(s:e) = true;
end

% スパイク回帰子（1フレーム=1列）
K  = nnz(mask);
Xc = zeros(T, K);
col = 0;
for t = 1:T
    if mask(t)
        col = col + 1;
        Xc(t,col) = 1;
    end
end
prop_censored = mean(mask);

X = [rp, Xc];

end