function plot_03_RSA_Embedded_Layer_PartialCorrelation_LayerNorm
% Layer-wise RSA after controlling for all other CLIP layers.
%
% For each layer, this function calculates a partial Spearman correlation
% between that layer's dissimilarity vector and the target dissimilarity
% vector while simultaneously controlling the other five layer vectors.
% Behavioral correlations are calculated separately for each participant;
% the plotted error bands are the across-participant SEM of raw partial rho.

close all
clc

paths = behav_dnn_paths;
feature_dir = fullfile(paths.root, ...
    'results_004_extractCLIPLayerNormActivation');

%% Settings

data_list = {'online1','online2'};
layer_list = { ...
    'trunk_stem', ...
    'trunk_stages_0', ...
    'trunk_stages_1', ...
    'trunk_stages_2', ...
    'trunk_stages_3', ...
    'finalFeatures_norm'};
layer_labels = {'Stem','Stage 0','Stage 1','Stage 2','Stage 3','Final'};

attr_names = {'Low-level color', 'Image statistics', 'Nutrition', ...
    'Process/whole', 'Taste/Sweet'};
behavior_names = {'Healthiness','Subjective value'};
behavior_cols = {'res_H','res_L'};

group_names = {'Lean','Obese'};
group_colors = {[1,0.5,0],[0,0.5,0]};
group_fill_colors = {[1.00,0.85,0.75],[0.80,0.92,0.80]};
attribute_color = [0.25,0.25,0.25];
bmi_cutoff = 25;

%% Image-attribute dissimilarity vectors

data_I = readtable(fullfile(paths.datasets, ...
    'food.pics.database.value.xlsx'));
attr_data = prepare_attribute_data(data_I);
dsv_attr = make_attribute_dsv(attr_data);

%% CLIP layer dissimilarity vectors

dsv_layers = make_layer_dsvs(feature_dir, 'CLIP', layer_list);
num_img = get_num_images_from_dsv(dsv_layers);
assert(num_img == height(data_I), ...
    'Attribute and CLIP feature files have different image counts.')

valid_layers = all(isfinite(dsv_layers), 2);
ranked_layers = nan(size(dsv_layers));
ranked_layers(valid_layers,:) = rank_columns(dsv_layers(valid_layers,:));

%% Partial RSA: image attributes

num_attributes = numel(attr_names);
num_layers = numel(layer_list);
partial_attr = nan(num_attributes, num_layers);
attribute_table = table();

for a = 1:num_attributes
    partial_attr(a,:) = partial_layer_correlations( ...
        dsv_layers, dsv_attr{a}, ranked_layers, valid_layers);

    fprintf('\nPartial RSA / Attribute: %s\n', attr_names{a})
    print_layer_summary(layer_list, partial_attr(a,:), []);

    for l = 1:num_layers
        row = table(string(attr_names{a}), string(layer_list{l}), ...
            partial_attr(a,l), ...
            'VariableNames', {'target','layer','partial_spearman_rho'});
        attribute_table = [attribute_table; row]; %#ok<AGROW>
    end

    figure_handle = figure('Color', 'w');
    plot_layer_curve(partial_attr(a,:), attribute_color);
    format_layer_axis(layer_labels, partial_attr(a,:));
    ylabel('Partial Spearman rho')
    save_figure_pair(figure_handle, paths.figures, sprintf( ...
        'fig_RSA_LayerNorm_Layers_partial_attribute_%02d', a));
end

%% Partial RSA: individual human ratings

behavior_subject_table = table();
behavior_summary_table = table();

for d = 1:numel(data_list)
    data_file = fullfile(paths.datasets, ['data_', data_list{d}], ...
        'data_responses.csv');
    data_R = readtable(data_file);
    subject_groups = get_subject_groups(data_R, bmi_cutoff);

    for b = 1:numel(behavior_names)
        group_mean = nan(numel(group_names), num_layers);
        group_sem = nan(numel(group_names), num_layers);

        figure_handle = figure('Color', 'w');
        hold on

        for g = 1:numel(group_names)
            subject_list = subject_groups{g};
            partial_subject = compute_subject_partial_rsa( ...
                data_R, subject_list, behavior_cols{b}, dsv_layers, ...
                ranked_layers, valid_layers, num_img);
            [group_mean(g,:), group_sem(g,:), valid_n] = ...
                mean_sem_nan(partial_subject);

            fprintf('\nPartial RSA / %s / %s / %s / n = %d\n', ...
                data_list{d}, behavior_names{b}, group_names{g}, ...
                numel(subject_list))
            print_layer_summary(layer_list, group_mean(g,:), ...
                group_sem(g,:));

            plot_layer_curve_with_sem(group_mean(g,:), group_sem(g,:), ...
                group_colors{g}, group_fill_colors{g});

            for s = 1:numel(subject_list)
                for l = 1:num_layers
                    row = table(string(data_list{d}), ...
                        string(behavior_names{b}), string(group_names{g}), ...
                        subject_list(s), string(layer_list{l}), ...
                        partial_subject(s,l), ...
                        'VariableNames', {'dataset','behavior','group', ...
                        'sub_ID','layer','partial_spearman_rho'});
                    behavior_subject_table = ...
                        [behavior_subject_table; row]; %#ok<AGROW>
                end
            end

            for l = 1:num_layers
                row = table(string(data_list{d}), ...
                    string(behavior_names{b}), string(group_names{g}), ...
                    string(layer_list{l}), valid_n(l), group_mean(g,l), ...
                    group_sem(g,l), ...
                    'VariableNames', {'dataset','behavior','group','layer', ...
                    'n_subjects','mean_partial_spearman_rho', ...
                    'sem_partial_spearman_rho'});
                behavior_summary_table = ...
                    [behavior_summary_table; row]; %#ok<AGROW>
            end
        end

        hold off
        format_layer_axis(layer_labels, ...
            [group_mean(:); group_mean(:)-group_sem(:); ...
            group_mean(:)+group_sem(:)]);
        ylabel('Mean partial Spearman rho +/- SEM')
        behavior_tag = lower(strrep(behavior_names{b}, ' ', '_'));
        save_figure_pair(figure_handle, paths.figures, sprintf( ...
            'fig_RSA_LayerNorm_Layers_partial_%s_%s', ...
            data_list{d}, behavior_tag));
    end
end

%% Save numeric results

output_xlsx = fullfile(paths.tables, ...
    'RSA_Embedded_Layer_PartialCorrelation_LayerNorm.xlsx');
output_mat = fullfile(paths.tables, ...
    'RSA_Embedded_Layer_PartialCorrelation_LayerNorm.mat');
writetable(attribute_table, fullfile(paths.tables, ...
    'RSA_Embedded_Layer_PartialCorrelation_LayerNorm_attributes.csv'));
writetable(behavior_summary_table, fullfile(paths.tables, ...
    'RSA_Embedded_Layer_PartialCorrelation_LayerNorm_behavior_summary.csv'));
writetable(behavior_subject_table, fullfile(paths.tables, ...
    'RSA_Embedded_Layer_PartialCorrelation_LayerNorm_behavior_subjects.csv'));
writetable(attribute_table, output_xlsx, 'Sheet', 'attributes', ...
    'WriteMode', 'overwritesheet');
writetable(behavior_summary_table, output_xlsx, ...
    'Sheet', 'behavior_summary', 'WriteMode', 'overwritesheet');
writetable(behavior_subject_table, output_xlsx, ...
    'Sheet', 'behavior_subjects', 'WriteMode', 'overwritesheet');
save(output_mat, 'attribute_table', 'behavior_summary_table', ...
    'behavior_subject_table', 'partial_attr', 'layer_list', ...
    'layer_labels', 'attr_names', 'behavior_names', 'bmi_cutoff');

fprintf('\nSaved partial-correlation results: %s\n', output_xlsx)

end

function attr_data = prepare_attribute_data(data_I)

nutrition = [data_I.protein_100g, data_I.fat_100g, ...
    data_I.carbs_100g];
nutrition_mean = mean(nutrition, 1, 'omitnan');
nutrition_sd = std(nutrition, 0, 1, 'omitnan');
nutrition_z = (nutrition - nutrition_mean) ./ nutrition_sd;

attr_data = { ...
    zscore([data_I.R, data_I.G, data_I.B]); ...
    zscore([data_I.contrast_sd_, data_I.complexity_norm, ...
        data_I.spatialFrequencies_medianpow_]); ...
    nutrition_z; ...
    data_I.food_1_wholeFoods_2_processedFoods; ...
    data_I.taste_1_sweet2_tasty};

end

function dsv_attr = make_attribute_dsv(attr_data)

dsv_attr = cell(size(attr_data));
for a = 1:numel(attr_data)
    dsv_attr{a} = get_upper_vector(get_DSM_Image(attr_data{a}));
end

end

function dsv_layers = make_layer_dsvs(feature_dir, model_name, layers)

first_file = fullfile(feature_dir, [model_name, '_', layers{1}, '.csv']);
first_data = read_dnn_feature_matrix(first_file);
num_img = size(first_data, 1);
dsv_layers = nan(num_img * (num_img - 1) / 2, numel(layers));

for l = 1:numel(layers)
    file_name = fullfile(feature_dir, [model_name, '_', layers{l}, '.csv']);
    if l == 1
        features = first_data;
    else
        features = read_dnn_feature_matrix(file_name);
    end
    assert(size(features,1) == num_img, ...
        'Layer files have inconsistent image counts: %s', file_name)
    dsv_layers(:,l) = get_upper_vector(1 - corr(features'));
    fprintf('CLIP / %s: %d images x %d features\n', ...
        layers{l}, size(features,1), size(features,2))
end

end

function partial_rho = partial_layer_correlations( ...
    dsv_layers, dsv_target, ranked_layers, valid_layers)

valid = valid_layers & isfinite(dsv_target);
assert(sum(valid) > size(dsv_layers,2) + 2, ...
    'Too few complete observations for partial correlation.')

if all(valid == valid_layers)
    layer_ranks = ranked_layers(valid,:);
else
    layer_ranks = rank_columns(dsv_layers(valid,:));
end
target_ranks = tiedrank(dsv_target(valid));
rank_correlation = corrcoef([layer_ranks, target_ranks]);
precision = pinv(rank_correlation);
target_index = size(rank_correlation,1);
partial_rho = -precision(1:end-1,target_index)' ./ ...
    sqrt(diag(precision(1:end-1,1:end-1))' * ...
    precision(target_index,target_index));

end

function ranked = rank_columns(data)

ranked = nan(size(data));
for column = 1:size(data,2)
    ranked(:,column) = tiedrank(data(:,column));
end

end

function subject_groups = get_subject_groups(data_R, bmi_cutoff)

subject_list = unique(data_R.sub_ID);
subject_bmi = nan(size(subject_list));
for s = 1:numel(subject_list)
    values = data_R.BMI(data_R.sub_ID == subject_list(s));
    subject_bmi(s) = mean(values, 'omitnan');
end
subject_groups = {subject_list(subject_bmi < bmi_cutoff), ...
    subject_list(subject_bmi >= bmi_cutoff)};

end

function partial_subject = compute_subject_partial_rsa( ...
    data_R, subject_list, rating_column, dsv_layers, ranked_layers, ...
    valid_layers, num_img)

partial_subject = nan(numel(subject_list), size(dsv_layers,2));
ratings_all = data_R.(rating_column);

for s = 1:numel(subject_list)
    subject_rows = data_R.sub_ID == subject_list(s);
    [~, order] = sort(data_R.img(subject_rows));
    ratings = ratings_all(subject_rows);
    ratings = ratings(order);
    if numel(ratings) ~= num_img
        warning('Subject %g has %d responses; expected %d. Skipped.', ...
            subject_list(s), numel(ratings), num_img)
        continue
    end
    target_dsv = get_upper_vector(get_DSM_Image(ratings));
    partial_subject(s,:) = partial_layer_correlations( ...
        dsv_layers, target_dsv, ranked_layers, valid_layers);
end

end

function [data_mean, data_sem, valid_n] = mean_sem_nan(data)

data_mean = mean(data, 1, 'omitnan');
valid_n = sum(isfinite(data), 1);
data_sem = std(data, 0, 1, 'omitnan') ./ sqrt(valid_n);

end

function plot_layer_curve(values, color)

plot(1:numel(values), values, 'o-', 'MarkerSize', 8, ...
    'LineWidth', 1, 'Color', color, 'MarkerEdgeColor', color, ...
    'MarkerFaceColor', color);

end

function plot_layer_curve_with_sem(values, sem, line_color, fill_color)

x = 1:numel(values);
values = values(:)';
sem = sem(:)';
fill([x, fliplr(x)], [values-sem, fliplr(values+sem)], fill_color, ...
    'EdgeColor', 'none', 'HandleVisibility', 'off');
plot(x, values, 'o-', 'MarkerSize', 8, 'LineWidth', 1, ...
    'Color', line_color, 'MarkerEdgeColor', line_color, ...
    'MarkerFaceColor', line_color);

end

function format_layer_axis(layer_labels, plotted_values)

finite_values = plotted_values(isfinite(plotted_values));
if isempty(finite_values)
    y_limits = [-0.1,0.1];
else
    lower = min([finite_values(:); 0]);
    upper = max([finite_values(:); 0]);
    padding = max(0.05 * (upper-lower), 0.01);
    y_limits = [lower-padding, upper+padding];
end
xlim([0.5, numel(layer_labels)+0.5])
ylim(y_limits)
set(gca, 'XTick', 1:numel(layer_labels), ...
    'XTickLabel', layer_labels, 'XTickLabelRotation', 45)
grid off
box off

end

function save_figure_pair(figure_handle, output_dir, base_name)

print(figure_handle, fullfile(output_dir, [base_name, '.eps']), '-depsc');
print(figure_handle, fullfile(output_dir, [base_name, '.png']), ...
    '-dpng', '-r300');

end

function print_layer_summary(layers, values, sem)

if isempty(sem)
    fprintf('%-22s %12s\n', 'Layer', 'partial rho')
    for l = 1:numel(layers)
        fprintf('%-22s %12.4f\n', layers{l}, values(l))
    end
else
    fprintf('%-22s %12s %12s\n', 'Layer', 'mean rho', 'SEM')
    for l = 1:numel(layers)
        fprintf('%-22s %12.4f %12.4f\n', ...
            layers{l}, values(l), sem(l))
    end
end

end

function num_img = get_num_images_from_dsv(dsv)

num_pairs = size(dsv,1);
num_img = (1 + sqrt(1 + 8*num_pairs)) / 2;
assert(abs(num_img-round(num_img)) <= eps(num_img), ...
    'Cannot infer image count from dissimilarity-vector length.')
num_img = round(num_img);

end

function vector = get_upper_vector(matrix)

vector = matrix(triu(true(size(matrix)), 1));

end
