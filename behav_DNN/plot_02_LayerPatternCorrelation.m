function plot_02_LayerPatternCorrelation

close all; clc;

paths = behav_dnn_paths;

%%%%% Settings %%%%%
feature_dir = paths.features;
model_name = 'CLIP';

layer_list = {
    'trunk_stem', ...
    'trunk_stages_0', ...
    'trunk_stages_1', ...
    'trunk_stages_2', ...
    'trunk_stages_3', ...
    'finalFeatures_norm'};

layer_label = {
    'stem', ...
    'stage0', ...
    'stage1', ...
    'stage2', ...
    'stage3', ...
    'finalFeatures'};

num_layer = numel(layer_list);
dsv_layer = cell(1, num_layer);

%%%%% Layerごとの画像間DSMを作成 %%%%%
for l = 1:num_layer

    file_name = fullfile(feature_dir, ...
        [model_name, '_', layer_list{l}, '.csv']);
    disp(file_name)

    data_A = read_dnn_feature_matrix(file_name); % images x features

    dsm_A = 1 - corr(data_A');    % images x images
    dsv_layer{l} = get_upper_vector(dsm_A);

    fprintf('%s: %d images x %d features\n', ...
        layer_list{l}, size(data_A,1), size(data_A,2))

end

%%%%% Layer間の活動パターン相関行列 %%%%%
r_layer = nan(num_layer, num_layer);

for i = 1:num_layer
    for j = 1:num_layer
        r_layer(i,j) = corr(dsv_layer{i}, dsv_layer{j}, ...
            'Type', 'Spearman', ...
            'Rows', 'pairwise');
    end
end

disp(array2table(r_layer, ...
    'VariableNames', layer_label, ...
    'RowNames', layer_label))

%%%%% 図示 %%%%%
figure(1)
imagesc(r_layer)
axis square
colorbar
clim([0,1])

set(gca, ...
    'XTick', 1:num_layer, ...
    'XTickLabel', layer_label, ...
    'XTickLabelRotation', 45, ...
    'YTick', 1:num_layer, ...
    'YTickLabel', layer_label)

title([model_name, ' layer pattern correlation'])

%%%%% 保存 %%%%%
writetable(array2table(r_layer, ...
    'VariableNames', layer_label, ...
    'RowNames', layer_label), ...
    fullfile(paths.tables, ['layerPatternCorr_', model_name, '.csv']), ...
    'WriteRowNames', true)

print(gcf, fullfile(paths.figures, ['layerPatternCorr_', model_name, '.eps']), '-depsc');

end

function dsv = get_upper_vector(dsm)

idx_upper = triu(true(size(dsm)), 1);
dsv = dsm(idx_upper);

end
