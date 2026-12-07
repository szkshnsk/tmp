function plot_02_RSA_Embedded_Healthiness

close all; clc

paths = behav_dnn_paths;

%%%%% Settings %%%%%
feature_dir = paths.features;
data_list = {'online1','online2'};
model_list = {'CLIP','CONV'};

grp_names = {'Lean','Obese'};
grp_clr = {[1,0.5,0],[0,0.5,0]}; % Lean, Obese
marker_clr = [0.6,0.6,0.6];

bmi_cutoff = 25;

%%%%% CNN DSMs %%%%%
dsv_CNN_by_model = cell(1, numel(model_list));

for m = 1:numel(model_list)

    file_name = fullfile(feature_dir, [model_list{m}, '_finalFeatures_norm.csv']);
    disp(file_name)
    data_A = read_dnn_feature_matrix(file_name); % images x features
    dsm_C = 1 - corr(data_A');               % images x images
    dsv_CNN_by_model{m} = get_upper_vector(dsm_C);

    fprintf('%s: %d images x %d features\n', ...
        model_list{m}, size(data_A,1), size(data_A,2))

end

num_img = size(dsm_C, 1);

%%%%% RSA for human ratings %%%%%
cnt_fig = 0;
for d = 1:numel(data_list)

    data_file = fullfile(paths.datasets, ['data_', data_list{d}], 'data_responses.csv');
    disp(data_file)

    data_R = readtable(data_file);
    sub_by_grp = get_subject_groups(data_R, bmi_cutoff);

    for g = 1:numel(grp_names)

        sub_list = sub_by_grp{g};
        r_data = nan(numel(sub_list), numel(model_list));

        for m = 1:numel(model_list)
            r_data(:,m) = compute_subject_rsa(data_R, sub_list, dsv_CNN_by_model{m}, num_img);
        end

        fprintf('\nDataset: %s / Group: %s / n = %d\n', ...
            data_list{d}, grp_names{g}, numel(sub_list))
        print_model_summary(r_data, model_list)
        print_paired_ttest(r_data, model_list)

        cnt_fig = cnt_fig + 1;
        figure(cnt_fig)
        plot_rsa_bar(r_data, model_list, grp_clr{g}, marker_clr)
        %title([data_list{d}, ' / ', grp_names{g}])
        fig_name = fullfile(paths.figures, ['fig_RSA_Healthiness_', data_list{d}, '_', grp_names{g}, '.eps']);

        print(gcf, fig_name, '-depsc');

    end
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

function r_data = compute_subject_rsa(data_R, sub_list, dsv_CNN, num_img)

r_data = nan(numel(sub_list), 1);

for s = 1:numel(sub_list)

    idx_sub = data_R.sub_ID == sub_list(s);
    [~, idx_sort] = sort(data_R.img(idx_sub));

    rating = data_R.res_H(idx_sub); % Perceived Healthiness
    rating = rating(idx_sort);

    if numel(rating) ~= num_img
        warning('Subject %g has %d responses; expected %d. Skipped.', ...
            sub_list(s), numel(rating), num_img)
        continue
    end

    dsm_R = get_DSM_Image(rating);
    dsv_R = get_upper_vector(dsm_R);

    r_data(s) = corr(dsv_CNN, dsv_R, ...
        'Type', 'Spearman', ...
        'Rows', 'pairwise');

end

end

function plot_rsa_bar(r_data, model_list, plot_clr, marker_clr)

num_model = numel(model_list);
[data_m, data_e] = mean_sem_nan(r_data);

hold on
bar(data_m, ...
    'FaceColor', plot_clr, ...
    'EdgeColor', plot_clr)

for m = 1:num_model
    y = r_data(:,m);
    y = y(~isnan(y));
    x = m + 0.3 * (rand(numel(y), 1) - 0.5);

    plot(x, y, 'o', ...
        'MarkerFaceColor', marker_clr, ...
        'MarkerEdgeColor', marker_clr, ...
        'MarkerSize', 7)
end

errorbar(1:num_model, data_m, data_e, '.k', 'LineWidth', 1)
hold off

axis square
xlim([0.5, num_model + 0.5])
ylim([-0.1,0.45])
set(gca, ...
    'XTick', 1:num_model, ...
    'XTickLabel', model_list, ...
    'YTick', [0,0.2,0.4])

end

function print_model_summary(r_data, model_list)

[data_m, data_e] = mean_sem_nan(r_data);

fprintf('%-10s %6s %10s %10s\n', 'Model', 'n', 'mean', 'SEM')
fprintf('%-10s %6s %10s %10s\n', '-----', '-', '----', '---')

for m = 1:numel(model_list)
    y = r_data(:,m);
    n = sum(~isnan(y));
    fprintf('%-10s %6d %10.4f %10.4f\n', ...
        model_list{m}, n, data_m(m), data_e(m))
end

end

function print_paired_ttest(r_data, model_list)

main_model_idx = 1;

if numel(model_list) < 2
    return
end

fprintf('\nPaired t-test: %s vs other models\n', model_list{main_model_idx})
fprintf('Tests use Fisher z-transformed RSA correlations.\n')
fprintf('%-20s %5s %8s %10s %10s %10s\n', ...
    'Comparison', 'n', 'df', 't', 'p_raw', 'p_bonf')
fprintf('%-20s %5s %8s %10s %10s %10s\n', ...
    '----------', '-', '--', '-', '-----', '------')

for m = 2:numel(model_list)

    y_main = r_data(:, main_model_idx);
    y_comp = r_data(:, m);
    idx_valid = ~isnan(y_main) & ~isnan(y_comp);

    if sum(idx_valid) < 2
        fprintf('%-15s %5d %10s %10s %10s\n', ...
            [model_list{main_model_idx}, ' vs ', model_list{m}], ...
            sum(idx_valid), 'NA', 'NA', 'NA')
        continue
    end

    z_main = fisher_z(y_main(idx_valid));
    z_comp = fisher_z(y_comp(idx_valid));
    [~, p_raw, ~, stats] = ttest(z_main, z_comp);
    p_bonf = min(p_raw * (numel(model_list) - 1), 1);

    fprintf('%-20s %5d %8.0f %10.3f %10.4f %10.4f\n', ...
        [model_list{main_model_idx}, ' vs ', model_list{m}], ...
        sum(idx_valid), stats.df, stats.tstat, p_raw, p_bonf)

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

function dsv = get_upper_vector(dsm)

idx_upper = triu(true(size(dsm)), 1);
dsv = dsm(idx_upper);

end
