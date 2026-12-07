function plot_03_RSA_Embedded_Layer_CorrelationMatrix_LayerNorm
% Plot the Spearman correlation matrix among CLIP layer DSM vectors.

close all
clc

paths = behav_dnn_paths;
feature_dir = fullfile(paths.root, ...
    'results_004_extractCLIPLayerNormActivation');
layers = { ...
    'trunk_stem', ...
    'trunk_stages_0', ...
    'trunk_stages_1', ...
    'trunk_stages_2', ...
    'trunk_stages_3', ...
    'finalFeatures_norm'};
labels = {'Stem','Stage 0','Stage 1','Stage 2','Stage 3','Final'};

first_file = fullfile(feature_dir, ['CLIP_', layers{1}, '.csv']);
first_features = read_dnn_feature_matrix(first_file);
num_images = size(first_features,1);
num_pairs = num_images * (num_images-1) / 2;
layer_dsv = nan(num_pairs, numel(layers));

for layer_index = 1:numel(layers)
    input_file = fullfile(feature_dir, ...
        ['CLIP_', layers{layer_index}, '.csv']);
    if layer_index == 1
        features = first_features;
    else
        features = read_dnn_feature_matrix(input_file);
    end
    assert(size(features,1) == num_images, ...
        'Layer files have inconsistent image counts: %s', input_file)
    layer_dsm = 1 - corr(features');
    layer_dsv(:,layer_index) = ...
        layer_dsm(triu(true(num_images),1));
end

layer_correlation = corr(layer_dsv, 'Type', 'Spearman', ...
    'Rows', 'pairwise');

matrix_table = array2table(layer_correlation, ...
    'VariableNames', matlab.lang.makeValidName(labels));
matrix_table = addvars(matrix_table, string(labels'), ...
    'Before', 1, 'NewVariableNames', 'Layer');

long_table = table();
for row_index = 1:numel(layers)
    for column_index = 1:numel(layers)
        row = table(string(layers{row_index}), ...
            string(layers{column_index}), ...
            layer_correlation(row_index,column_index), ...
            'VariableNames', {'layer_1','layer_2','spearman_rho'});
        long_table = [long_table; row]; %#ok<AGROW>
    end
end

output_csv = fullfile(paths.tables, ...
    'RSA_Embedded_Layer_CorrelationMatrix_LayerNorm.csv');
output_xlsx = fullfile(paths.tables, ...
    'RSA_Embedded_Layer_CorrelationMatrix_LayerNorm.xlsx');
output_mat = fullfile(paths.tables, ...
    'RSA_Embedded_Layer_CorrelationMatrix_LayerNorm.mat');
writetable(matrix_table, output_csv);
writetable(matrix_table, output_xlsx, 'Sheet', 'matrix', ...
    'WriteMode', 'overwritesheet');
writetable(long_table, output_xlsx, 'Sheet', 'long_format', ...
    'WriteMode', 'overwritesheet');
save(output_mat, 'layer_correlation', 'layer_dsv', 'layers', 'labels');

figure_handle = figure('Color', 'w', 'Units', 'inches', ...
    'Position', [1,1,5.4,4.8]);
imagesc(layer_correlation, [-1,1]);
axis image
colormap(blue_white_red(256))
colorbar
set(gca, 'XTick', 1:numel(labels), 'XTickLabel', labels, ...
    'YTick', 1:numel(labels), 'YTickLabel', labels, ...
    'XTickLabelRotation', 45, 'TickLength', [0,0]);
xlabel('CLIP layer')
ylabel('CLIP layer')

for row_index = 1:numel(labels)
    for column_index = 1:numel(labels)
        value = layer_correlation(row_index,column_index);
        if abs(value) >= 0.55
            text_color = [1,1,1];
        else
            text_color = [0,0,0];
        end
        text(column_index, row_index, sprintf('%.3f', value), ...
            'HorizontalAlignment', 'center', 'Color', text_color, ...
            'FontSize', 8);
    end
end

figure_base = fullfile(paths.figures, ...
    'fig_RSA_Embedded_Layer_CorrelationMatrix_LayerNorm');
print(figure_handle, [figure_base, '.eps'], '-depsc');
print(figure_handle, [figure_base, '.png'], '-dpng', '-r300');

disp(matrix_table)
fprintf('Saved correlation matrix: %s\n', output_csv)

end

function colors = blue_white_red(number_of_colors)

half = floor(number_of_colors/2);
blue_to_white = [linspace(0,1,half)', linspace(0,1,half)', ...
    ones(half,1)];
white_to_red = [ones(number_of_colors-half,1), ...
    linspace(1,0,number_of_colors-half)', ...
    linspace(1,0,number_of_colors-half)'];
colors = [blue_to_white; white_to_red];

end
