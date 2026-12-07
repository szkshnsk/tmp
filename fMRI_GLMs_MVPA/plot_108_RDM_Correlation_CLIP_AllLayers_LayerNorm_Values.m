function plot_108_RDM_Correlation_CLIP_AllLayers_LayerNorm_Values
% Correlation matrix among six CLIP-layer RDMs and predicted/observed value.
%
% The seven RDMs saved by
% run_mvpa_rsa008_CLIP_AllLayers_CLIPPredValue are combined with an
% observed-subjective-value RDM. Correlations are calculated separately
% for each participant using the same cross-run trial pairs as the RSA.
% Group means are calculated in Fisher-z space and transformed back to r
% for the correlation-matrix figure.

close all; clc;

%% Settings and paths

subjects = arrayfun(@(x) sprintf('%03d', x), 1:31, ...
    'UniformOutput', false);
glm_name = 'glm_000_mvpa';
analysis_name = 'rsa_108_CLIP_AllLayers_LayerNorm_CLIPPredValue';
model_names = { ...
    'Layer 1: trunk stem', ...
    'Layer 2: stage 0', ...
    'Layer 3: stage 1', ...
    'Layer 4: stage 2', ...
    'Layer 5: stage 3', ...
    'Layer 6: final features', ...
    'CLIP-predicted value', ...
    'Observed value'};
short_names = { ...
    'L1 stem', 'L2 stage 0', 'L3 stage 1', 'L4 stage 2', ...
    'L5 stage 3', 'L6 final', 'Predicted value', 'Observed value'};

derivatives_dir = '/Volumes/mri_suzuki7/FOOD_MRI/derivatives';
script_dir = fileparts(mfilename('fullpath'));
output_dir = fullfile(script_dir, ...
    'figures_RDM_Correlation_108_LayerNorm');
if ~isfolder(output_dir), mkdir(output_dir); end

num_subjects = numel(subjects);
num_models = numel(model_names);
subject_correlation = NaN(num_models, num_models, num_subjects);
num_cross_run_pairs = zeros(num_subjects, 1);

%% Participant-level RDM correlations

for subject_index = 1:num_subjects
    subject = subjects{subject_index};
    settings_file = fullfile(derivatives_dir, ['sub-', subject], ...
        'glm_model', glm_name, analysis_name, 'RSA_settings.mat');
    assert(isfile(settings_file), ...
        'RSA settings not found for sub-%s: %s', subject, settings_file)

    saved = load(settings_file, 'target_dsms', 'rating_value', ...
        'chunks', 'target_names');
    required_fields = {'target_dsms','rating_value','chunks', ...
        'target_names'};
    assert(all(isfield(saved, required_fields)), ...
        'Required variables are missing from %s.', settings_file)
    assert(numel(saved.target_dsms) == 7, ...
        'Expected seven saved RDMs in %s.', settings_file)
    assert(numel(saved.rating_value) == numel(saved.chunks), ...
        'Rating/chunk length mismatch in %s.', settings_file)

    expected_names = [ ...
        "trunk_stem"; ...
        "trunk_stages_0"; ...
        "trunk_stages_1"; ...
        "trunk_stages_2"; ...
        "trunk_stages_3"; ...
        "finalFeatures_norm"; ...
        "CLIP_predicted_subjective_value"];
    assert(isequal(string(saved.target_names(:)), expected_names), ...
        'Unexpected target order in %s.', settings_file)

    num_trials = numel(saved.rating_value);
    run_dsm = squareform(pdist(saved.chunks(:), 'hamming'));
    cross_run_mask = triu(true(num_trials), 1) & run_dsm ~= 0;
    num_cross_run_pairs(subject_index) = nnz(cross_run_mask);

    all_rdms = saved.target_dsms(:);
    observed_value_rdm = squareform(pdist( ...
        saved.rating_value(:), 'euclidean'));
    observed_value_rdm(run_dsm == 0) = NaN;
    observed_value_rdm(1:num_trials+1:end) = 0;
    all_rdms{8} = observed_value_rdm;

    rdm_vectors = NaN(num_cross_run_pairs(subject_index), num_models);
    for model_index = 1:num_models
        rdm = all_rdms{model_index};
        assert(isequal(size(rdm), [num_trials, num_trials]), ...
            'RDM size mismatch for sub-%s, model %d.', ...
            subject, model_index)
        rdm_vectors(:, model_index) = rdm(cross_run_mask);
    end
    assert(all(isfinite(rdm_vectors(:))), ...
        'Non-finite cross-run RDM entries found for sub-%s.', subject)

    subject_correlation(:,:,subject_index) = corr(rdm_vectors, ...
        'Type', 'Pearson', 'Rows', 'pairwise');
end

%% Fisher-z group summary

clipped_r = min(max(subject_correlation, -1 + eps), 1 - eps);
subject_fisher_z = atanh(clipped_r);
for model_index = 1:num_models
    subject_fisher_z(model_index, model_index, :) = NaN;
end

mean_fisher_z = mean(subject_fisher_z, 3, 'omitnan');
sem_fisher_z = std(subject_fisher_z, 0, 3, 'omitnan') ./ ...
    sqrt(sum(isfinite(subject_fisher_z), 3));
mean_r = tanh(mean_fisher_z);
mean_r(1:num_models+1:end) = 1;
mean_r(abs(mean_r) < 5e-4) = 0;
mean_fisher_z(1:num_models+1:end) = 0;
sem_fisher_z(1:num_models+1:end) = 0;

valid_names = matlab.lang.makeValidName(short_names);
mean_r_table = array2table(mean_r, 'VariableNames', valid_names, ...
    'RowNames', short_names);
mean_z_table = array2table(mean_fisher_z, ...
    'VariableNames', valid_names, 'RowNames', short_names);
sem_z_table = array2table(sem_fisher_z, ...
    'VariableNames', valid_names, 'RowNames', short_names);
writetable(mean_r_table, fullfile(output_dir, ...
    'RDM_correlation_group_mean_r.csv'), 'WriteRowNames', true);
writetable(mean_z_table, fullfile(output_dir, ...
    'RDM_correlation_group_mean_FisherZ.csv'), 'WriteRowNames', true);
writetable(sem_z_table, fullfile(output_dir, ...
    'RDM_correlation_group_SEM_FisherZ.csv'), 'WriteRowNames', true);

%% Long-format participant-level output

num_rows = num_subjects * num_models * num_models;
subject_column = strings(num_rows, 1);
row_model = strings(num_rows, 1);
column_model = strings(num_rows, 1);
correlation_r = NaN(num_rows, 1);
fisher_z = NaN(num_rows, 1);
row_index = 0;
for subject_index = 1:num_subjects
    for model_row = 1:num_models
        for model_column = 1:num_models
            row_index = row_index + 1;
            subject_column(row_index) = "sub-" + subjects{subject_index};
            row_model(row_index) = model_names{model_row};
            column_model(row_index) = model_names{model_column};
            correlation_r(row_index) = ...
                subject_correlation(model_row, model_column, subject_index);
            fisher_z(row_index) = ...
                subject_fisher_z(model_row, model_column, subject_index);
        end
    end
end
participant_table = table(subject_column, row_model, column_model, ...
    correlation_r, fisher_z, 'VariableNames', ...
    {'subject','row_model','column_model','correlation_r','fisher_z'});
writetable(participant_table, fullfile(output_dir, ...
    'RDM_correlation_by_subject.csv'));

pair_count_table = table("sub-" + string(subjects(:)), ...
    num_cross_run_pairs, 'VariableNames', ...
    {'subject','num_cross_run_pairs'});
writetable(pair_count_table, fullfile(output_dir, ...
    'RDM_correlation_cross_run_pair_counts.csv'));

%% Correlation-matrix figure

figure('Color', 'w', 'Units', 'centimeters', ...
    'Position', [2 2 21 18]);
imagesc(mean_r, [-1 1]);
axis square
colormap(diverging_colormap(256));
colorbar_handle = colorbar;
colorbar_handle.Label.String = 'Mean correlation (r)';
set(gca, 'XTick', 1:num_models, 'XTickLabel', short_names, ...
    'YTick', 1:num_models, 'YTickLabel', short_names, ...
    'XTickLabelRotation', 45, 'TickLength', [0 0], ...
    'FontName', 'Arial', 'FontSize', 10, 'Box', 'off');
xlabel('RDM');
ylabel('RDM');
title({'RDM correlation matrix', ...
    'Group mean across participants (Fisher-z averaged)'});

for row = 1:num_models
    for column = 1:num_models
        text_color = [0 0 0];
        if abs(mean_r(row,column)) > 0.55
            text_color = [1 1 1];
        end
        text(column, row, sprintf('%.2f', mean_r(row,column)), ...
            'HorizontalAlignment', 'center', ...
            'VerticalAlignment', 'middle', ...
            'FontName', 'Arial', 'FontSize', 9, ...
            'Color', text_color);
    end
end

print(gcf, fullfile(output_dir, ...
    'RDM_correlation_CLIP_AllLayers_Predicted_Observed.eps'), '-depsc');
print(gcf, fullfile(output_dir, ...
    'RDM_correlation_CLIP_AllLayers_Predicted_Observed.png'), ...
    '-dpng', '-r300');
savefig(gcf, fullfile(output_dir, ...
    'RDM_correlation_CLIP_AllLayers_Predicted_Observed.fig'));

save(fullfile(output_dir, ...
    'RDM_correlation_CLIP_AllLayers_Predicted_Observed.mat'), ...
    'subjects', 'model_names', 'short_names', 'subject_correlation', ...
    'subject_fisher_z', 'mean_r', 'mean_fisher_z', 'sem_fisher_z', ...
    'num_cross_run_pairs');

fprintf('RDM correlation outputs saved in:\n%s\n', output_dir)

end

function colors = diverging_colormap(num_colors)

anchors = [0.230 0.299 0.754; 1.000 1.000 1.000; 0.706 0.016 0.150];
anchor_x = [0 0.5 1];
query_x = linspace(0, 1, num_colors);
colors = interp1(anchor_x, anchors, query_x, 'linear');

end
