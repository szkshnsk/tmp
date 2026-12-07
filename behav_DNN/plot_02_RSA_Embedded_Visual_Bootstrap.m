function plot_02_RSA_Embedded_Visual_Bootstrap

close all; clc

paths = behav_dnn_paths;

%%%%% 全体の設定 %%%%%
file_CNN_list = {'CLIP','CONV'};
attr_names = {'Low-level color', 'Image statistics', 'Nutrition', ...
              'Process/whole', 'Taste/Sweet'};
attr_file_labels = {'LowLevelColor', 'ImageStatistics', 'Nutrition', ...
                    'ProcessWhole', 'TasteSweet'};

bar_clr = [0.35,0.35,0.35];
num_boot = 10000;
rng(1);

%%%%% 画像属性の読み込み %%%%%
data_I = readtable(fullfile(paths.datasets, 'food.pics.database.value.xlsx'));

%%%%% 画像属性の準備 %%%%%
%%%%% 栄養価だけ欠損値があるので処理
X_nutrition = [data_I.protein_100g, data_I.fat_100g, data_I.carbs_100g];
mu = mean(X_nutrition, 1, 'omitnan');
sd = std(X_nutrition, 0, 1, 'omitnan');
X_nutrition_z = bsxfun(@rdivide, bsxfun(@minus, X_nutrition, mu), sd);
%%%%% 全ての属性をまとめる
attr_data = {
    zscore([data_I.R, data_I.G, data_I.B])
    zscore([data_I.contrast_sd_, data_I.complexity_norm, data_I.spatialFrequencies_medianpow_])
    X_nutrition_z
    data_I.food_1_wholeFoods_2_processedFoods
    data_I.taste_1_sweet2_tasty
};

%%%%% 画像属性DSMの準備 %%%%%
dsm_attr = cell(1, numel(attr_names));
dsv_attr = cell(1, numel(attr_names));

for a = 1:numel(attr_names)
    dsm_attr{a} = squareform(pdist(attr_data{a}, 'euclidean'));
    dsv_attr{a} = get_upper_vector(dsm_attr{a});
end

%%%%% CNN DSMの準備 %%%%%
dsm_CNN = cell(1, numel(file_CNN_list));
dsv_CNN = cell(1, numel(file_CNN_list));

for m = 1:numel(file_CNN_list)

    file_CNN = file_CNN_list{m};

    file_name = fullfile(paths.features, [file_CNN, '_finalFeatures_norm.csv']);
    disp(file_name)

    data_A = read_dnn_feature_matrix(file_name); % images x features

    dsm_CNN{m} = 1 - corr(data_A');
    dsv_CNN{m} = get_upper_vector(dsm_CNN{m});

    fprintf('%s: %d images x %d features\n', file_CNN, size(data_A,1), size(data_A,2))

end

num_img = size(dsm_CNN{1}, 1);

%%%%% RSA実行 %%%%%
r_data = nan(numel(attr_names), numel(file_CNN_list));

for m = 1:numel(file_CNN_list)

    file_CNN = file_CNN_list{m};

    fprintf('\nModel: %s\n', file_CNN)

    for a = 1:numel(attr_names)

        r_data(a,m) = corr(dsv_CNN{m}, dsv_attr{a}, 'Type', 'Spearman', 'Rows', 'pairwise');

        fprintf('%-18s rho = %.4f\n', attr_names{a}, r_data(a,m))

    end
end

%%%%% ブートストラップ検定: CLIP vs CONV %%%%%
clip_idx = find(strcmp(file_CNN_list, 'CLIP'));
conv_idx = find(strcmp(file_CNN_list, 'CONV'));

if ~isempty(clip_idx) && ~isempty(conv_idx)

    diff_boot = nan(numel(attr_names), num_boot);
    obs_diff = r_data(:,clip_idx) - r_data(:,conv_idx);
    bootstrap_indices = randi(num_img, num_img, num_boot);
    [pair_row, pair_col] = find(triu(true(num_img), 1));

    fprintf('\nBootstrap test: CLIP - CONV\n')
    fprintf('Resampling unit: image, with replacement\n')
    fprintf('Number of bootstrap samples: %d\n', num_boot)

    % Extract all model and attribute dissimilarities for a bootstrap sample
    % once, then compute their Spearman correlation matrix together. This is
    % equivalent to the original nested calculation but avoids repeatedly
    % ranking the same model dissimilarity vectors.
    parfor b = 1:num_boot
        idx_boot = bootstrap_indices(:,b);
        source_linear_index = sub2ind([num_img,num_img], ...
            idx_boot(pair_row), idx_boot(pair_col));
        boot_data = nan(numel(pair_row), ...
            numel(file_CNN_list) + numel(attr_names));

        for m = 1:numel(file_CNN_list)
            boot_data(:,m) = dsm_CNN{m}(source_linear_index);
        end
        for a = 1:numel(attr_names)
            boot_data(:,numel(file_CNN_list) + a) = ...
                dsm_attr{a}(source_linear_index);
        end

        corr_boot = corr(boot_data, 'Type', 'Spearman', 'Rows', 'pairwise');
        attr_columns = numel(file_CNN_list) + (1:numel(attr_names));
        diff_boot(:,b) = (corr_boot(clip_idx,attr_columns) - ...
            corr_boot(conv_idx,attr_columns))';
    end

    fprintf('\n%-18s %10s %10s %10s %10s\n', ...
        'Attribute', 'obs_diff', 'CI_low', 'CI_high', 'p_boot')
    fprintf('%-18s %10s %10s %10s %10s\n', ...
        '---------', '--------', '------', '-------', '------')

    ci_boot = nan(numel(attr_names), 2);
    p_boot = nan(numel(attr_names), 1);
    for a = 1:numel(attr_names)

        diff_tmp = diff_boot(a,:);
        diff_tmp = diff_tmp(~isnan(diff_tmp));

        if isempty(diff_tmp)
            ci_boot(a,:) = [NaN, NaN];
            p_boot(a) = NaN;
        else
            ci_boot(a,:) = prctile(diff_tmp, [2.5, 97.5]);
            p_lower = (sum(diff_tmp <= 0) + 1) / (numel(diff_tmp) + 1);
            p_upper = (sum(diff_tmp >= 0) + 1) / (numel(diff_tmp) + 1);
            p_boot(a) = min(2 * min(p_lower, p_upper), 1);
        end

        fprintf('%-18s %10.4f %10.4f %10.4f %10.4f\n', ...
            attr_names{a}, obs_diff(a), ci_boot(a,1), ci_boot(a,2), ...
            p_boot(a))

    end

    results_table = table(string(attr_names'), r_data(:,clip_idx), ...
        r_data(:,conv_idx), obs_diff, ci_boot(:,1), ci_boot(:,2), p_boot, ...
        'VariableNames', {'attribute','rho_CLIP','rho_ConvNeXt', ...
        'difference_CLIP_minus_ConvNeXt','CI95_low','CI95_high', ...
        'p_bootstrap_two_sided'});
    output_csv = fullfile(paths.tables, ...
        'RSA_Embedded_Visual_Bootstrap.csv');
    output_xlsx = fullfile(paths.tables, ...
        'RSA_Embedded_Visual_Bootstrap.xlsx');
    output_mat = fullfile(paths.tables, ...
        'RSA_Embedded_Visual_Bootstrap.mat');
    writetable(results_table, output_csv);
    writetable(results_table, output_xlsx, 'Sheet', 'bootstrap_results', ...
        'WriteMode', 'overwritesheet');
    save(output_mat, 'results_table', 'r_data', 'diff_boot', ...
        'bootstrap_indices', 'num_boot', 'attr_names', 'file_CNN_list');
    fprintf('Saved bootstrap results: %s\n', output_csv)
end

%%%%% 図示 %%%%%
for a = 1:numel(attr_names)

    figure(a)

    bar(r_data(a,:), 'FaceColor', bar_clr, 'EdgeColor', bar_clr)
    axis square
    xlim([0.5, numel(file_CNN_list) + 0.5])
    ylim([-0.1,0.35])
    set(gca, 'XTick', 1:numel(file_CNN_list), 'XTickLabel', file_CNN_list, 'YTick', [0,0.1,0.2,0.3])
    title(attr_names{a})

    fig_name = fullfile(paths.figures, sprintf( ...
        'fig_RSA_Embedded_Visual_Bootstrap_%02d_%s.eps', ...
        a, attr_file_labels{a}));
    print(gcf, fig_name, '-depsc');
    fprintf('Saved figure: %s\n', fig_name)

end

end

function dsv = get_upper_vector(dsm)

idx_upper = triu(true(size(dsm)), 1);
dsv = dsm(idx_upper);

end
