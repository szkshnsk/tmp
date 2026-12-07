function plot_01_predictSV_online_CLIP_CONVNEXT_meanSEM
% Plot subject-level prediction accuracy for the two online datasets.
%
% Accuracy is the subject-level val_corr_mean written by
% run_001_predictSubjectValue_Data.ipynb. For each subject this value is the
% Fisher-z mean of five validation-fold Pearson correlations, transformed
% back to r. Group means and SEMs in this script are calculated directly
% across those subject-level correlation coefficients. Chance-level tests
% are two-sided one-sample t-tests of Fisher-z-transformed subject values
% against zero (r = 0 is equivalent to z = 0).

close all
clc

paths = behav_dnn_paths;

%% Settings

datasets = struct( ...
    'key', {'online1','online2'}, ...
    'label', {'Online 1','Online 2'}, ...
    'expected_n_lean', {106,107}, ...
    'expected_n_obese', {88,93});

models = struct( ...
    'file_label', {'CLIP','CONV'}, ...
    'plot_label', {'CLIP','ConvNeXt'}, ...
    'color', {[1 0.5 0],[0.45 0.45 0.45]});

groups = struct( ...
    'key', {'lean','obese'}, ...
    'label', {'Lean','Obese'});

bmi_threshold = 25;
font_name = 'Arial';
font_size = 9;
line_width = 1;
cap_size = 6;

num_datasets = numel(datasets);
num_groups = numel(groups);
num_models = numel(models);

mean_accuracy = NaN(num_datasets, num_groups, num_models);
sem_accuracy = NaN(num_datasets, num_groups, num_models);
sd_accuracy = NaN(num_datasets, num_groups, num_models);
mean_fisher_z = NaN(num_datasets, num_groups, num_models);
sem_fisher_z = NaN(num_datasets, num_groups, num_models);
t_chance = NaN(num_datasets, num_groups, num_models);
df_chance = NaN(num_datasets, num_groups, num_models);
p_chance = NaN(num_datasets, num_groups, num_models);
n_subjects = zeros(num_datasets, num_groups, num_models);
subject_tables = cell(num_datasets, num_models);

%% Read subject-level cross-validation correlations

for dataset_index = 1:num_datasets
    reference_table = table();

    for model_index = 1:num_models
        input_file = fullfile(paths.prediction, sprintf( ...
            'scoreList_individual_%s_%s.csv', ...
            models(model_index).file_label, datasets(dataset_index).key));
        assert(isfile(input_file), 'Prediction result not found: %s', input_file)

        data = readtable(input_file, 'VariableNamingRule', 'preserve');
        required_variables = {'sub_ID','BMI','val_corr_mean'};
        assert(all(ismember(required_variables, data.Properties.VariableNames)), ...
            'Required columns are missing from %s', input_file)
        data = sortrows(data, 'sub_ID');
        assert(all(isfinite(data.BMI)) && all(isfinite(data.val_corr_mean)), ...
            'Non-finite BMI or validation correlation found in %s', input_file)

        if model_index == 1
            reference_table = data(:, {'sub_ID','BMI'});
        else
            assert(isequal(data.sub_ID, reference_table.sub_ID) && ...
                max(abs(data.BMI - reference_table.BMI)) < 1e-12, ...
                'Subject IDs or BMI values do not match across models for %s.', ...
                datasets(dataset_index).label)
        end

        subject_tables{dataset_index,model_index} = data;
        is_lean = data.BMI < bmi_threshold;
        group_masks = {is_lean, ~is_lean};

        for group_index = 1:num_groups
            values = data.val_corr_mean(group_masks{group_index});
            assert(all(abs(values) < 1), ...
                'Correlation outside (-1, 1) found in %s', input_file)
            fisher_z = atanh(values);
            n = numel(values);
            n_subjects(dataset_index,group_index,model_index) = n;
            mean_accuracy(dataset_index,group_index,model_index) = mean(values);
            sd_accuracy(dataset_index,group_index,model_index) = std(values, 0);
            sem_accuracy(dataset_index,group_index,model_index) = ...
                std(values, 0) / sqrt(n);
            mean_fisher_z(dataset_index,group_index,model_index) = ...
                mean(fisher_z);
            sem_fisher_z(dataset_index,group_index,model_index) = ...
                std(fisher_z, 0) / sqrt(n);
            [~, p_value, ~, test_stats] = ttest(fisher_z, 0, ...
                'Tail', 'both');
            t_chance(dataset_index,group_index,model_index) = ...
                test_stats.tstat;
            df_chance(dataset_index,group_index,model_index) = ...
                test_stats.df;
            p_chance(dataset_index,group_index,model_index) = p_value;
        end
    end

    expected_n = [datasets(dataset_index).expected_n_lean, ...
        datasets(dataset_index).expected_n_obese];
    observed_n = squeeze(n_subjects(dataset_index,:,:));
    assert(all(observed_n == repmat(expected_n', 1, num_models), 'all'), ...
        ['Unexpected group size for %s. Expected lean N = %d and ', ...
        'obese N = %d.'], datasets(dataset_index).label, ...
        expected_n(1), expected_n(2))
end

num_chance_tests = numel(p_chance);
p_chance_bonferroni = min(p_chance * num_chance_tests, 1);

%% Create long-format summary and subject tables

summary_table = table();
subject_table = table();
for dataset_index = 1:num_datasets
    for group_index = 1:num_groups
        for model_index = 1:num_models
            row = table( ...
                string(datasets(dataset_index).key), ...
                string(datasets(dataset_index).label), ...
                string(groups(group_index).key), ...
                string(groups(group_index).label), ...
                string(models(model_index).plot_label), ...
                n_subjects(dataset_index,group_index,model_index), ...
                mean_accuracy(dataset_index,group_index,model_index), ...
                sem_accuracy(dataset_index,group_index,model_index), ...
                sd_accuracy(dataset_index,group_index,model_index), ...
                mean_fisher_z(dataset_index,group_index,model_index), ...
                sem_fisher_z(dataset_index,group_index,model_index), ...
                t_chance(dataset_index,group_index,model_index), ...
                df_chance(dataset_index,group_index,model_index), ...
                p_chance(dataset_index,group_index,model_index), ...
                p_chance_bonferroni(dataset_index,group_index,model_index), ...
                'VariableNames', {'dataset','dataset_label','group', ...
                'group_label','model','n_subjects','mean_val_corr', ...
                'sem_val_corr','sd_val_corr','mean_fisher_z', ...
                'sem_fisher_z','t_vs_zero','df','p_vs_zero', ...
                'p_vs_zero_bonferroni'});
            summary_table = [summary_table; row]; %#ok<AGROW>
        end
    end

    for model_index = 1:num_models
        data = subject_tables{dataset_index,model_index};
        group = repmat("obese", height(data), 1);
        group(data.BMI < bmi_threshold) = "lean";
        fisher_z = atanh(data.val_corr_mean);
        model_subjects = table( ...
            repmat(string(datasets(dataset_index).key), height(data), 1), ...
            repmat(string(models(model_index).plot_label), height(data), 1), ...
            data.sub_ID, data.BMI, group, data.val_corr_mean, fisher_z, ...
            'VariableNames', {'dataset','model','sub_ID','BMI','group', ...
            'val_corr_mean','fisher_z'});
        subject_table = [subject_table; model_subjects]; %#ok<AGROW>
    end
end

summary_table = sortrows(summary_table, {'dataset','group','model'});
subject_table = sortrows(subject_table, {'dataset','group','model','sub_ID'});

summary_csv = fullfile(paths.tables, ...
    'predictSV_online_CLIP_CONVNEXT_meanSEM.csv');
statistics_xlsx = fullfile(paths.tables, ...
    'predictSV_online_CLIP_CONVNEXT_meanSEM.xlsx');
results_mat = fullfile(paths.tables, ...
    'predictSV_online_CLIP_CONVNEXT_meanSEM.mat');

writetable(summary_table, summary_csv);
writetable(summary_table, statistics_xlsx, ...
    'Sheet', 'group_summary', 'WriteMode', 'overwritesheet');
writetable(subject_table, statistics_xlsx, ...
    'Sheet', 'subject_values', 'WriteMode', 'overwritesheet');
save(results_mat, 'summary_table', 'subject_table', 'mean_accuracy', ...
    'sem_accuracy', 'sd_accuracy', 'mean_fisher_z', 'sem_fisher_z', ...
    't_chance', 'df_chance', 'p_chance', 'p_chance_bonferroni', ...
    'n_subjects', 'datasets', 'models', 'groups', 'bmi_threshold', ...
    'num_chance_tests');

%% Plot Online 1 and Online 2

figure_handle = figure('Color', 'w', 'Units', 'inches', ...
    'Position', [1 1 7.2 3.3]);
layout = tiledlayout(figure_handle, 1, num_datasets, ...
    'TileSpacing', 'compact', 'Padding', 'compact');

all_upper = mean_accuracy + sem_accuracy;
y_upper = max(all_upper(:));
y_upper = ceil((y_upper + 0.02) * 10) / 10;
y_upper = max(y_upper, 0.1);

for dataset_index = 1:num_datasets
    ax = nexttile(layout, dataset_index);
    panel_mean = squeeze(mean_accuracy(dataset_index,:,:));
    panel_sem = squeeze(sem_accuracy(dataset_index,:,:));

    bars = bar(ax, panel_mean, 'grouped');
    hold(ax, 'on')
    for model_index = 1:num_models
        bars(model_index).FaceColor = models(model_index).color;
        bars(model_index).EdgeColor = models(model_index).color;
        errorbar(ax, bars(model_index).XEndPoints, ...
            panel_mean(:,model_index), panel_sem(:,model_index), ...
            'k.', 'LineWidth', line_width, 'CapSize', cap_size);
    end
    hold(ax, 'off')

    xticks(ax, 1:num_groups)
    xticklabels(ax, {groups.label})
    xlim(ax, [0.5, num_groups + 0.5])
    ylim(ax, [0, y_upper])
    ylabel(ax, 'Mean validation correlation (r) +/- SEM')
    title(ax, sprintf('%s: N = %d lean and %d obese', ...
        datasets(dataset_index).label, ...
        datasets(dataset_index).expected_n_lean, ...
        datasets(dataset_index).expected_n_obese), ...
        'FontWeight', 'normal')
    grid(ax, 'off')
    box(ax, 'off')
    ax.FontName = font_name;
    ax.FontSize = font_size;
end

legend(bars, {models.plot_label}, 'Location', 'northoutside', ...
    'Orientation', 'horizontal', 'Box', 'off');

figure_eps = fullfile(paths.figures, ...
    'fig_predictSV_online_CLIP_CONVNEXT_meanSEM.eps');
figure_png = fullfile(paths.figures, ...
    'fig_predictSV_online_CLIP_CONVNEXT_meanSEM.png');
print(figure_handle, figure_eps, '-depsc');
print(figure_handle, figure_png, '-dpng', '-r300');

fprintf('Saved figure: %s\n', figure_eps)
fprintf('Saved preview: %s\n', figure_png)
fprintf('Saved summary table: %s\n', summary_csv)
fprintf('Saved Excel workbook: %s\n', statistics_xlsx)
disp(summary_table)

end
