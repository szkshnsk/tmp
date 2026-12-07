function plot_02_RSA_Embedded_Visual

close all; clc

paths = behav_dnn_paths;

%%%%% 全体の設定 %%%%%
file_CNN_list = {'CLIP','CONV'};
attr_names = {'Low-level color', 'Image statistics', 'Nutrition', ...
              'Process/whole', 'Taste/Sweet'};

bar_clr = [0.35,0.35,0.35];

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
dsv_attr = cell(1, numel(attr_names));

for a = 1:numel(attr_names)
    dsm_I = squareform(pdist(attr_data{a}, 'euclidean'));
    dsv_attr{a} = get_upper_vector(dsm_I);
end

%%%%% RSA実行 %%%%%
r_data = nan(numel(attr_names), numel(file_CNN_list));

for m = 1:numel(file_CNN_list)

    file_CNN = file_CNN_list{m};

    file_name = fullfile(paths.features, [file_CNN, '_finalFeatures_norm.csv']);
    disp(file_name)

    data_A = read_dnn_feature_matrix(file_name); % images x features

    dsm_C = 1 - corr(data_A');
    dsv_CNN = get_upper_vector(dsm_C);

    fprintf('\nModel: %s\n', file_CNN)

    for a = 1:numel(attr_names)

        r_data(a,m) = corr(dsv_CNN, dsv_attr{a}, 'Type', 'Spearman', 'Rows', 'pairwise');

        fprintf('%-18s rho = %.4f\n', attr_names{a}, r_data(a,m))

    end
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

end

end

function dsv = get_upper_vector(dsm)

idx_upper = triu(true(size(dsm)), 1);
dsv = dsm(idx_upper);

end
