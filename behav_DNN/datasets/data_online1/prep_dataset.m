function prep_dataset
%%
close all; clc;

script_dir = fileparts(mfilename('fullpath'));

%%%%% データの読み込み %%%%%
data_T = readtable(fullfile(script_dir, 'Exp_Food1_pilot.csv'), ...
    'ReadVariableNames', true);
head(data_T)

%%%%% 被験者を除外 %%%%%
idx_excluded = strcmp(data_T.Excluded,'excluded');
data_T(idx_excluded,:) = [];
data_T(:,end) = [];

%%%%% データの整型 %%%%%
sub_list = unique(data_T.sub_ID)';
cond_list = {'res_L','res_T','res_H'};
num_imgs = 896;
data_save = nan(numel(sub_list) * num_imgs, 7);
for i = 1:length(sub_list)

    % 被験者のインデックス
    idx_sub = (data_T.sub_ID == sub_list(i));
    data_sub = nan(num_imgs, numel(cond_list));

    for c = 1:length(cond_list)

        % 各条件のインデックス
        idx_cond = strcmp(data_T.Response,cond_list{c});

        % 使用するデータのインデックス
        idx_tmp = (idx_sub & idx_cond);

        % 各被験者＆各条件のデータ
        if sum(idx_tmp) ~= 1
            error('Expected one row for subject %g and condition %s.', ...
                sub_list(i), cond_list{c})
        end
        data_sub(:,c) = table2array(data_T(idx_tmp,1:num_imgs))';

    end

    data_sub_ID = sub_list(i) * ones(num_imgs,1);
    idx_meta = find(idx_sub, 1, 'first');
    data_sub_sex = (strcmp(data_T.Gender(idx_meta),'F') + 1) * ones(num_imgs,1);
    data_sub_BMI = data_T.BMI(idx_meta) * ones(num_imgs,1);
    data_sub_img = (1:num_imgs)';

    data_block = [data_sub_ID,data_sub_sex,data_sub_BMI,data_sub_img,data_sub];
    row_idx = (i - 1) * num_imgs + (1:num_imgs);
    data_save(row_idx,:) = data_block;

end

% 最終的なデータの保存
data_T_save = array2table(data_save, 'VariableNames', {'sub_ID','sex','BMI','img','res_L','res_T','res_H'});
writetable(data_T_save, fullfile(script_dir, 'data_responses.csv'));

end
