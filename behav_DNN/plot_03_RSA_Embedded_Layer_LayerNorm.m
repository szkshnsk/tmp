function plot_03_RSA_Embedded_Layer_LayerNorm
% Layer-wise RSA using native post-LayerNorm CLIP features from run_004.

close all; clc;

paths = behav_dnn_paths;

%%%%% Settings %%%%%
feature_dir = fullfile(paths.root, ...
    'results_004_extractCLIPLayerNormActivation');
data_root = paths.datasets;
data_list = {'online1','online2'};

model_list = {'CLIP'};
layer_list = cell(1, numel(model_list));
layer_list{1} = {
    'trunk_stem', ...
    'trunk_stages_0', ...
    'trunk_stages_1', ...
    'trunk_stages_2', ...
    'trunk_stages_3', ...
    'finalFeatures_norm'};

attr_names = {'Low-level color', 'Image statistics', 'Nutrition', ...
    'Process/whole', 'Taste/Sweet'};

behavior_names = {'Healthiness','Subjective value'};
behavior_cols = {'res_H','res_L'};

grp_names = {'Lean','Obese'};
grp_clr = {[1,0.5,0],[0,0.5,0]};
grp_fill_clr = {[1.00,0.85,0.75],[0.80,0.92,0.80]};

model_clr = {[0.25,0.25,0.25]};
model_face_clr = {[0.25,0.25,0.25]};
bmi_cutoff = 25;

%%%%% Image attributes %%%%%
data_I = readtable(fullfile(data_root, 'food.pics.database.value.xlsx'));
[attr_data, attr_names] = prepare_attribute_data(data_I, attr_names);
dsv_attr = make_attribute_dsv(attr_data);

%%%%% CNN DSMs %%%%%
dsv_CNN_by_model = cell(1, numel(model_list));

for m = 1:numel(model_list)
    dsv_CNN_by_model{m} = make_layer_dsvs( ...
        feature_dir, model_list{m}, layer_list{m});
end

num_img = get_num_images_from_dsv(dsv_CNN_by_model{1});

%%%%% RSA: image attributes x CNN layers %%%%%
r_attr = nan(numel(attr_names), numel(layer_list{1}), numel(model_list));

for m = 1:numel(model_list)
    for a = 1:numel(attr_names)
        r_attr(a,:,m) = corr_layers(dsv_CNN_by_model{m}, dsv_attr{a});

        fprintf('\nModel: %s / Attribute: %s\n', ...
            model_list{m}, attr_names{a})
        disp(r_attr(a,:,m))
    end
end

for a = 1:numel(attr_names)
    figure(a)
    hold on

    for m = 1:numel(model_list)
        plot_layer_curve( ...
            squeeze(r_attr(a,:,m)), ...
            model_clr{m}, ...
            model_face_clr{m});
    end

    hold off
    format_layer_axis(layer_list{1}, get_attr_ylim(a))
    %title(attr_names{a})
    print(gcf, fullfile(paths.figures, sprintf( ...
        'fig_RSA_LayerNorm_Layers_attribute_%02d.eps', a)), '-depsc');
end

%%%%% RSA: human ratings x CNN layers %%%%%
cnt_fig = numel(attr_names);

for d = 1:numel(data_list)

    data_file = fullfile(data_root, ['data_', data_list{d}], ...
        'data_responses.csv');
    disp(data_file)

    data_R = readtable(data_file);
    sub_by_grp = get_subject_groups(data_R, bmi_cutoff);

    for b = 1:numel(behavior_names)

        cnt_fig = cnt_fig + 1;
        figure(cnt_fig)
        hold on

        for g = 1:numel(grp_names)

            sub_list = sub_by_grp{g};
            r_sub = compute_subject_rsa( ...
                data_R, sub_list, behavior_cols{b}, ...
                dsv_CNN_by_model{1}, num_img);

            [r_m, r_e] = mean_sem_nan(r_sub);

            fprintf('\nDataset: %s / %s / %s / n = %d\n', ...
                data_list{d}, behavior_names{b}, ...
                grp_names{g}, numel(sub_list))
            print_layer_summary(layer_list{1}, r_m, r_e)

            plot_layer_curve_with_sem( ...
                r_m, r_e, grp_clr{g}, grp_fill_clr{g});

        end

        hold off
        format_layer_axis(layer_list{1}, [0,0.35])
        %title([data_list{d}, ' / ', behavior_names{b}])
        behavior_tag = lower(strrep(behavior_names{b}, ' ', '_'));
        print(gcf, fullfile(paths.figures, sprintf( ...
            'fig_RSA_LayerNorm_Layers_%s_%s.eps', ...
            data_list{d}, behavior_tag)), ...
            '-depsc');

    end
end

end

function [attr_data, attr_names] = prepare_attribute_data(data_I, attr_names)

X_nutrition = [data_I.protein_100g, ...
    data_I.fat_100g, ...
    data_I.carbs_100g];
X_nutrition_z = zscore_omitnan(X_nutrition);

attr_data = {
    zscore([data_I.R, data_I.G, data_I.B])
    zscore([data_I.contrast_sd_, ...
        data_I.complexity_norm, ...
        data_I.spatialFrequencies_medianpow_])
    X_nutrition_z
    data_I.food_1_wholeFoods_2_processedFoods
    data_I.taste_1_sweet2_tasty
    };

attr_names = attr_names(:)';

end

function X_z = zscore_omitnan(X)

mu = mean(X, 1, 'omitnan');
sd = std(X, 0, 1, 'omitnan');
X_z = bsxfun(@rdivide, bsxfun(@minus, X, mu), sd);

end

function dsv_attr = make_attribute_dsv(attr_data)

dsv_attr = cell(1, numel(attr_data));

for a = 1:numel(attr_data)
    dsm_I = get_DSM_Image(attr_data{a});
    dsv_attr{a} = get_upper_vector(dsm_I);
end

end

function dsv_CNN = make_layer_dsvs(feature_dir, model_name, layers)

first_file = fullfile(feature_dir, [model_name, '_', layers{1}, '.csv']);
first_data = read_dnn_feature_matrix(first_file);
num_img = size(first_data, 1);
dsv_CNN = nan(num_img * (num_img - 1) / 2, numel(layers));

for l = 1:numel(layers)

    file_name = fullfile(feature_dir, ...
        [model_name, '_', layers{l}, '.csv']);
    disp(file_name)

    if l == 1
        data_A = first_data;
    else
        data_A = read_dnn_feature_matrix(file_name); % images x features
    end
    if size(data_A, 1) ~= num_img
        error('Layer files have inconsistent image counts: %s', file_name)
    end
    dsm_C = 1 - corr(data_A');                     % images x images
    dsv_CNN(:,l) = get_upper_vector(dsm_C);

    fprintf('%s / %s: %d images x %d features\n', ...
        model_name, layers{l}, size(data_A,1), size(data_A,2))

end

end

function r_layers = corr_layers(dsv_CNN, dsv_target)

r_layers = nan(1, size(dsv_CNN, 2));

for l = 1:size(dsv_CNN, 2)
    r_layers(l) = corr(dsv_CNN(:,l), dsv_target, ...
        'Type', 'Spearman', ...
        'Rows', 'pairwise');
end

end

function sub_by_grp = get_subject_groups(data_R, bmi_cutoff)

sub_list = unique(data_R.sub_ID);
bmi_sub = nan(numel(sub_list), 1);

for s = 1:numel(sub_list)
    idx_sub = data_R.sub_ID == sub_list(s);
    bmi_tmp = data_R.BMI(idx_sub);
    bmi_tmp = bmi_tmp(~isnan(bmi_tmp));

    if ~isempty(bmi_tmp)
        bmi_sub(s) = mean(bmi_tmp);
    end
end

sub_by_grp = cell(1, 2);
sub_by_grp{1} = sub_list(bmi_sub < bmi_cutoff);
sub_by_grp{2} = sub_list(bmi_sub >= bmi_cutoff);

end

function r_sub = compute_subject_rsa(data_R, sub_list, rating_col, dsv_CNN, num_img)

r_sub = nan(numel(sub_list), size(dsv_CNN, 2));

for s = 1:numel(sub_list)

    idx_sub = data_R.sub_ID == sub_list(s);
    [~, idx_sort] = sort(data_R.img(idx_sub));

    rating_all = data_R.(rating_col);
    rating = rating_all(idx_sub);
    rating = rating(idx_sort);

    if numel(rating) ~= num_img
        warning('Subject %g has %d responses; expected %d. Skipped.', ...
            sub_list(s), numel(rating), num_img)
        continue
    end

    dsm_R = get_DSM_Image(rating);
    dsv_R = get_upper_vector(dsm_R);
    r_sub(s,:) = corr_layers(dsv_CNN, dsv_R);

end

end

function [data_m, data_e] = mean_sem_nan(data)

data_m = nan(1, size(data,2));
data_e = nan(1, size(data,2));

for i = 1:size(data,2)
    y = data(:,i);
    y = y(~isnan(y));

    if isempty(y)
        continue
    end

    data_m(i) = mean(y);
    data_e(i) = std(y) / sqrt(numel(y));
end

end

function plot_layer_curve(y, line_clr, face_clr)

plot(1:numel(y), y, 'o-', ...
    'MarkerSize', 8, ...
    'LineWidth', 1, ...
    'Color', line_clr, ...
    'MarkerEdgeColor', line_clr, ...
    'MarkerFaceColor', face_clr);

end

function plot_layer_curve_with_sem(y, e, line_clr, fill_clr)

x = 1:numel(y);
y = y(:)';
e = e(:)';

hold on
fill([x fliplr(x)], [y - e, fliplr(y + e)], ...
    fill_clr, ...
    'EdgeColor', 'none');
plot(x, y, 'o-', ...
    'MarkerSize', 8, ...
    'LineWidth', 1, ...
    'Color', line_clr, ...
    'MarkerEdgeColor', line_clr, ...
    'MarkerFaceColor', line_clr);
hold off

end

function format_layer_axis(layers, y_lim)

xlim([0.5, numel(layers) + 0.5])
ylim(y_lim)
set(gca, ...
    'XTick', 1:numel(layers), ...
    'XTickLabel', clean_layer_labels(layers), ...
    'XTickLabelRotation', 45)

if y_lim(2) <= 0.35
    set(gca, 'YTick', [0,0.1,0.2,0.3])
else
    set(gca, 'YTick', [0,0.5,1])
end

end

function labels = clean_layer_labels(layers)

labels = strrep(layers, 'trunk_', '');
labels = strrep(labels, 'stages_', 'stage');
labels = strrep(labels, 'head_global_pool_pool', 'pool');
labels = strrep(labels, 'head_proj', 'proj');
labels = strrep(labels, '_', '-');

end

function y_lim = get_attr_ylim(attr_idx)

if attr_idx == 1
    y_lim = [0,1];
else
    y_lim = [0,0.35];
end

end

function print_layer_summary(layers, data_m, data_e)

fprintf('%-18s %10s %10s\n', 'Layer', 'mean', 'SEM')
fprintf('%-18s %10s %10s\n', '-----', '----', '---')

for l = 1:numel(layers)
    fprintf('%-18s %10.4f %10.4f\n', ...
        layers{l}, data_m(l), data_e(l))
end

end

function num_img = get_num_images_from_dsv(dsv_CNN)

num_pairs = size(dsv_CNN, 1);
num_img = (1 + sqrt(1 + 8 * num_pairs)) / 2;

if abs(num_img - round(num_img)) > eps
    error('Cannot infer image count from DSV length.')
end

num_img = round(num_img);

end

function dsv = get_upper_vector(dsm)

idx_upper = triu(true(size(dsm)), 1);
dsv = dsm(idx_upper);

end
