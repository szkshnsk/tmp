function plot_106_RSA_ROI_CLIP_AllLayers_LayerNorm(result_file, output_dir, ...
    save_figures, sv_result_file)
% Plot bilateral ROI RSA across six CLIP layers, predicted SV, and actual SV.
%
% For each subject and layer, left/right Fisher-z values are averaged and
% transformed back to Spearman's rho. The plotted mean and SEM are then
% calculated across subjects on the rho scale. One EPS file is written for
% every bilateral ROI in the current recommended ROI manifest. Predicted
% SV and actual SV are shown as the seventh and eighth points.
% Statistical inference uses two-sided one-sample t-tests against zero on
% the bilateral Fisher-z values. Bonferroni correction is applied across
% every ROI-by-series test, while the plot remains on the Spearman-rho scale.
%
% Optional inputs are primarily intended for validation/testing:
%   result_file   combined long-format output from the ROI RSA
%   output_dir    directory for tables, MAT file, and EPS figures
%   save_figures  true (default) or false
%   sv_result_file combined long-format output from the SV ROI RSA

close all

%% Paths and settings

script_dir = fileparts(mfilename('fullpath'));
default_result_file = fullfile(script_dir, ...
    'results_108_CLIP_AllLayers_LayerNorm_CLIPPredValue_ROIs', ...
    ['roi_rsa_CLIP_AllLayers_LayerNorm_CLIPPredValue_', ...
    'all_subjects.csv']);
default_sv_result_file = fullfile(script_dir, 'results_000_SV_ROIs', ...
    'roi_rsa_SV_all_subjects.csv');
default_output_dir = fullfile(script_dir, ...
    'figures_ROI_CLIP_AllLayers_LayerNorm');

if nargin < 1 || isempty(result_file)
    result_file = default_result_file;
end
if nargin < 2 || isempty(output_dir)
    output_dir = default_output_dir;
end
if nargin < 3 || isempty(save_figures)
    save_figures = true;
end
if nargin < 4 || isempty(sv_result_file)
    sv_result_file = default_sv_result_file;
end

roi_manifest_file = fullfile(script_dir, 'atlas', ...
    'roi_recommended', 'roi_manifest.csv');
layer_manifest_file = fullfile(fileparts(result_file), ...
    'layer_manifest.csv');
figure_dir = fullfile(output_dir, 'panels_bilateral');

plot_color = [1 0.5 0];
line_width = 1;
marker_size = 20;
cap_size = 5;
font_name = 'Arial';
font_size = 9;
y_axis_lower_limit = -0.001;
y_axis_padding = 1.08;
alpha = 0.05;

if ~isfolder(output_dir), mkdir(output_dir); end
if save_figures && ~isfolder(figure_dir), mkdir(figure_dir); end

%% Read and validate inputs

assert(isfile(result_file), ...
    ['Combined AllLayers ROI result was not found: %s\n', ...
    ['Run run_mvpa_rsa108_CLIP_AllLayers_LayerNorm_', ...
    'CLIPPredValue_ROIs ', ...
    'first.']], result_file)
assert(isfile(sv_result_file), ...
    ['Combined SV ROI result was not found: %s\n', ...
    'Run run_mvpa_rsa000_SV_ROIs first.'], sv_result_file)
assert(isfile(roi_manifest_file), ...
    'Current ROI manifest was not found: %s', roi_manifest_file)
assert(isfile(layer_manifest_file), ...
    'Layer manifest was not found: %s', layer_manifest_file)

% Explicitly set the CSV delimiter. MATLAB's delimiter auto-detection can
% otherwise misinterpret underscore-rich layer names in this small file.
csv_options = {'Delimiter', ',', 'VariableNamingRule', 'preserve', ...
    'TextType', 'string'};
results = readtable(result_file, csv_options{:});
sv_results = readtable(sv_result_file, csv_options{:});
roi_manifest = readtable(roi_manifest_file, csv_options{:});
layer_manifest = readtable(layer_manifest_file, csv_options{:});

required_result_vars = {'subject','layer_index','layer_name','roi_index', ...
    'roi','atlas','family','hemisphere','stage','nvox_common','usable', ...
    'rho_CLIP_Spearman','z_CLIP_Spearman'};
required_roi_vars = {'roi_index','roi','atlas','family','hemisphere', ...
    'stage','nvox_common'};
required_layer_vars = {'layer_index','layer_name','feature_file'};
required_sv_vars = {'subject','roi_index','roi','atlas','family', ...
    'hemisphere','stage','nvox_common','usable','rho_SV_Spearman', ...
    'z_SV_Spearman'};

assert(all(ismember(required_result_vars, ...
    results.Properties.VariableNames)), ...
    'Required columns are missing from %s', result_file)
assert(all(ismember(required_roi_vars, ...
    roi_manifest.Properties.VariableNames)), ...
    'Required columns are missing from %s', roi_manifest_file)
assert(all(ismember(required_layer_vars, ...
    layer_manifest.Properties.VariableNames)), ...
    'Required columns are missing from %s', layer_manifest_file)
assert(all(ismember(required_sv_vars, ...
    sv_results.Properties.VariableNames)), ...
    'Required columns are missing from %s', sv_result_file)

% Restrict this cortical analysis to the prespecified cortical ROI set.
% Remove the same ROIs from the source tables before pairing hemispheres,
% computing statistics, and defining the Bonferroni comparison family.
excluded_roi_bases = ["BN_Value_NAcc"; "BN_Value_Insula"; ...
    "BN_Value_Amygdala"];
manifest_base_names = regexprep(roi_manifest.roi, '_[LR]$', '');
roi_manifest = roi_manifest(~ismember(manifest_base_names, ...
    excluded_roi_bases), :);
results_base_names = regexprep(results.roi, '_[LR]$', '');
results = results(~ismember(results_base_names, excluded_roi_bases), :);
sv_base_names = regexprep(sv_results.roi, '_[LR]$', '');
sv_results = sv_results(~ismember(sv_base_names, excluded_roi_bases), :);

roi_manifest = sortrows(roi_manifest, 'roi_index');
layer_manifest = sortrows(layer_manifest, 'layer_index');
results = sortrows(results, {'subject','layer_index','roi_index'});
sv_results = sortrows(sv_results, {'subject','roi_index'});

assert(all(results.usable), ...
    'One or more subject-by-layer ROI results are marked unusable.')
assert(all(isfinite(results.z_CLIP_Spearman)), ...
    'One or more Fisher-z values are non-finite.')
assert(all(sv_results.usable), ...
    'One or more subject-by-ROI SV results are marked unusable.')
assert(all(isfinite(sv_results.z_SV_Spearman)), ...
    'One or more SV Fisher-z values are non-finite.')
assert(isequal(unique(results.layer_index, 'stable'), ...
    layer_manifest.layer_index), ...
    'Layer indices do not match the layer manifest.')
assert(isequal(unique(results.layer_name, 'stable'), ...
    layer_manifest.layer_name), ...
    'Layer names do not match the layer manifest.')

subjects = unique(results.subject, 'stable');
num_subjects = numel(subjects);
num_model_series = height(layer_manifest);
num_series = num_model_series + 1;
num_unilateral_rois = height(roi_manifest);
assert(height(results) == ...
    num_subjects * num_model_series * num_unilateral_rois, ...
    'The subject-by-layer-by-ROI result table is incomplete.')
assert(height(sv_results) == num_subjects * num_unilateral_rois && ...
    isequal(unique(sv_results.subject, 'stable'), subjects), ...
    'The subject-by-ROI SV result table is incomplete or mismatched.')

series_manifest = layer_manifest;
if ~ismember('series_type', series_manifest.Properties.VariableNames)
    series_manifest.series_type = ...
        repmat("CLIP layer", num_model_series, 1);
end
sv_manifest_row = table(max(layer_manifest.layer_index) + 1, "SV", ...
    string(sv_result_file), "subjective value", ...
    'VariableNames', {'layer_index','layer_name','feature_file', ...
    'series_type'});
series_manifest = [series_manifest; sv_manifest_row];

%% Match every left ROI to its right-hemisphere counterpart

is_left = endsWith(roi_manifest.roi, "_L");
left_meta = roi_manifest(is_left, :);
roi_base = regexprep(left_meta.roi, '_L$', '');
right_names = roi_base + "_R";
[right_found, right_rows] = ismember(right_names, roi_manifest.roi);
assert(all(right_found), ...
    'At least one left ROI has no right-hemisphere counterpart.')
right_meta = roi_manifest(right_rows, :);

assert(height(left_meta) * 2 == num_unilateral_rois, ...
    'The ROI manifest contains an unmatched hemisphere entry.')
assert(all(left_meta.atlas == right_meta.atlas) && ...
    all(left_meta.family == right_meta.family) && ...
    all(left_meta.stage == right_meta.stage), ...
    'Left/right ROI metadata do not match.')

num_rois = height(left_meta);
roi_table = table(roi_base, left_meta.roi, right_meta.roi, ...
    left_meta.atlas, left_meta.family, left_meta.stage, ...
    left_meta.nvox_common, right_meta.nvox_common, ...
    'VariableNames', {'roi','roi_left','roi_right','atlas','family', ...
    'stage','nvox_common_left','nvox_common_right'});

%% Combine hemispheres within subject

left_z = NaN(num_subjects, num_series, num_rois);
right_z = NaN(num_subjects, num_series, num_rois);
bilateral_z = NaN(num_subjects, num_series, num_rois);
bilateral_rho = NaN(num_subjects, num_series, num_rois);

for roi_index = 1:num_rois
    for layer_index = 1:num_model_series
        layer_id = layer_manifest.layer_index(layer_index);
        left_rows = results.roi == roi_table.roi_left(roi_index) & ...
            results.layer_index == layer_id;
        right_rows = results.roi == roi_table.roi_right(roi_index) & ...
            results.layer_index == layer_id;

        left_data = sortrows(results(left_rows, :), 'subject');
        right_data = sortrows(results(right_rows, :), 'subject');
        assert(height(left_data) == num_subjects && ...
            height(right_data) == num_subjects && ...
            isequal(left_data.subject, right_data.subject) && ...
            isequal(left_data.subject, sort(subjects)), ...
            'Incomplete left/right subject pairing for %s, layer %d.', ...
            roi_table.roi(roi_index), layer_id)

        left_z(:,layer_index,roi_index) = left_data.z_CLIP_Spearman;
        right_z(:,layer_index,roi_index) = right_data.z_CLIP_Spearman;
    end

    left_rows = sv_results.roi == roi_table.roi_left(roi_index);
    right_rows = sv_results.roi == roi_table.roi_right(roi_index);
    left_data = sortrows(sv_results(left_rows, :), 'subject');
    right_data = sortrows(sv_results(right_rows, :), 'subject');
    assert(height(left_data) == num_subjects && ...
        height(right_data) == num_subjects && ...
        isequal(left_data.subject, right_data.subject) && ...
        isequal(left_data.subject, sort(subjects)), ...
        'Incomplete left/right SV subject pairing for %s.', ...
        roi_table.roi(roi_index))
    left_z(:,num_series,roi_index) = left_data.z_SV_Spearman;
    right_z(:,num_series,roi_index) = right_data.z_SV_Spearman;
end

bilateral_z(:,:,:) = (left_z + right_z) ./ 2;
bilateral_rho(:,:,:) = tanh(bilateral_z);

%% Across-subject mean, SEM, and one-sample tests

n_subjects = squeeze(sum(isfinite(bilateral_rho), 1))';
mean_rho = squeeze(mean(bilateral_rho, 1, 'omitnan'))';
sem_rho = squeeze(std(bilateral_rho, 0, 1, 'omitnan'))' ./ ...
    sqrt(n_subjects);

t_statistic = NaN(num_rois, num_series);
degrees_freedom = NaN(num_rois, num_series);
p_two_sided = NaN(num_rois, num_series);
for roi_index = 1:num_rois
    for layer_index = 1:num_series
        z = bilateral_z(:,layer_index,roi_index);
        [~, p_two_sided(roi_index,layer_index), ~, stats] = ...
            ttest(z, 0, 'Tail', 'both');
        t_statistic(roi_index,layer_index) = stats.tstat;
        degrees_freedom(roi_index,layer_index) = stats.df;
    end
end

num_comparisons = num_rois * num_series;
p_bonferroni = min(p_two_sided * num_comparisons, 1);

%% Long-format output tables

summary_table = table();
subject_table = table();
for roi_index = 1:num_rois
    roi_summary = table( ...
        repmat(roi_table.roi(roi_index), num_series, 1), ...
        repmat(roi_table.roi_left(roi_index), num_series, 1), ...
        repmat(roi_table.roi_right(roi_index), num_series, 1), ...
        repmat(roi_table.atlas(roi_index), num_series, 1), ...
        repmat(roi_table.family(roi_index), num_series, 1), ...
        repmat(roi_table.stage(roi_index), num_series, 1), ...
        series_manifest.layer_index, series_manifest.layer_name, ...
        series_manifest.series_type, series_manifest.feature_file, ...
        n_subjects(roi_index,:)', ...
        mean_rho(roi_index,:)', sem_rho(roi_index,:)', ...
        t_statistic(roi_index,:)', degrees_freedom(roi_index,:)', ...
        p_two_sided(roi_index,:)', p_bonferroni(roi_index,:)', ...
        p_bonferroni(roi_index,:)' < alpha, ...
        'VariableNames', {'roi','roi_left','roi_right','atlas','family', ...
        'stage','series_index','series_name','series_type','source_file', ...
        'n_subjects', ...
        'mean_spearman_rho','sem_spearman_rho','t_statistic', ...
        'degrees_freedom','p_two_sided','p_bonferroni', ...
        'significant_bonferroni_05'});
    summary_table = [summary_table; roi_summary]; %#ok<AGROW>

    for layer_index = 1:num_series
        roi_subjects = table( ...
            sort(subjects), ...
            repmat(roi_table.roi(roi_index), num_subjects, 1), ...
            repmat(series_manifest.layer_index(layer_index), ...
                num_subjects, 1), ...
            repmat(series_manifest.layer_name(layer_index), ...
                num_subjects, 1), ...
            repmat(series_manifest.series_type(layer_index), ...
                num_subjects, 1), ...
            left_z(:,layer_index,roi_index), ...
            right_z(:,layer_index,roi_index), ...
            bilateral_z(:,layer_index,roi_index), ...
            bilateral_rho(:,layer_index,roi_index), ...
            'VariableNames', {'subject','roi','series_index','series_name', ...
            'series_type', ...
            'left_fisher_z','right_fisher_z','bilateral_mean_fisher_z', ...
            'bilateral_spearman_rho'});
        subject_table = [subject_table; roi_subjects]; %#ok<AGROW>
    end
end

summary_table = sortrows(summary_table, {'roi','series_index'});
subject_table = sortrows(subject_table, {'roi','series_index','subject'});

summary_csv = fullfile(output_dir, ...
    'ROI_RSA_CLIP_AllLayers_LayerNorm_bilateral_mean_SEM.csv');
subject_csv = fullfile(output_dir, ...
    'ROI_RSA_CLIP_AllLayers_LayerNorm_bilateral_subject_values.csv');
statistics_xlsx = fullfile(output_dir, ...
    'ROI_RSA_CLIP_AllLayers_LayerNorm_bilateral_statistics.xlsx');
results_mat = fullfile(output_dir, ...
    'ROI_RSA_CLIP_AllLayers_LayerNorm_bilateral_results.mat');

writetable(summary_table, summary_csv);
writetable(subject_table, subject_csv);
writetable(summary_table, statistics_xlsx, ...
    'Sheet', 'group_statistics', 'WriteMode', 'overwritesheet');
writetable(subject_table, statistics_xlsx, ...
    'Sheet', 'subject_values', 'WriteMode', 'overwritesheet');
save(results_mat, 'summary_table', 'subject_table', 'roi_table', ...
    'layer_manifest', 'series_manifest', 'subjects', 'left_z', 'right_z', ...
    'bilateral_z', ...
    'bilateral_rho', 'mean_rho', 'sem_rho', 'n_subjects', ...
    't_statistic', 'degrees_freedom', 'p_two_sided', ...
    'p_bonferroni', 'num_comparisons', 'alpha');

%% One EPS figure per bilateral ROI

if save_figures
    upper_extent = mean_rho + sem_rho;
    finite_upper = upper_extent(isfinite(upper_extent));
    if isempty(finite_upper)
        y_axis_upper_limit = 0.01;
    else
        y_axis_upper_limit = max(finite_upper) * y_axis_padding;
        y_axis_upper_limit = max(y_axis_upper_limit, 0.01);
    end

    x = 1:num_series;
    layer_labels = make_layer_labels(series_manifest.layer_name);
    for roi_index = 1:num_rois
        fig = figure('Color', 'w');
        ax = axes(fig); %#ok<LAXES>
        errorbar(ax, x, mean_rho(roi_index,:), sem_rho(roi_index,:), ...
            'o-', 'Color', plot_color, 'MarkerFaceColor', plot_color, ...
            'MarkerEdgeColor', plot_color, 'LineWidth', line_width, ...
            'MarkerSize', marker_size, 'CapSize', cap_size);

        xlim(ax, [0.5, num_series + 0.5])
        ylim(ax, [y_axis_lower_limit, y_axis_upper_limit])
        xticks(ax, x)
        xticklabels(ax, layer_labels)
        xtickangle(ax, 45)
        ylabel(ax, 'Mean Spearman rho +/- SEM')
        title(ax, make_roi_label(roi_table.roi(roi_index)), ...
            'Interpreter', 'none')
        grid(ax, 'off')
        box(ax, 'off')
        ax.FontName = font_name;
        ax.FontSize = font_size;
        ax.TickLabelInterpreter = 'none';

        figure_name = sprintf('%02d_%s_CLIP_AllLayers_LayerNorm.eps', ...
            roi_index, make_file_label(roi_table.roi(roi_index)));
        print(fig, fullfile(figure_dir, figure_name), '-depsc');
        close(fig)
    end
end

fprintf('Saved group statistics: %s\n', summary_csv)
fprintf('Saved subject values: %s\n', subject_csv)
fprintf('Saved Excel workbook: %s\n', statistics_xlsx)
fprintf(['Inference: two-sided one-sample t-tests against zero on ', ...
    'bilateral Fisher-z values; Bonferroni correction across %d tests.\n'], ...
    num_comparisons)
if save_figures
    fprintf('Saved %d ROI-specific EPS figures: %s\n', ...
        num_rois, figure_dir)
end

end

function labels = make_layer_labels(layer_names)

labels = string(layer_names);
labels = strrep(labels, 'trunk_stem', 'stem');
labels = strrep(labels, 'trunk_stages_', 'stage');
labels = strrep(labels, 'finalFeatures_norm', 'final');
labels = strrep(labels, 'CLIP_predicted_subjective_value', 'predicted SV');
labels(labels == "SV") = "actual SV";

end

function label = make_roi_label(roi_name)

label = string(roi_name);
label = erase(label, 'Wang_');
label = erase(label, 'BN_Ventral_');
label = erase(label, 'BN_Dorsal_');
label = erase(label, 'BN_PFC_');
label = erase(label, 'BN_Value_');
label = strrep(label, 'IPS0_1', 'IPS0/1');
label = strrep(label, '_MTplus', '/MT+');
label = strrep(label, '_', ' ');

end

function label = make_file_label(roi_name)

label = regexprep(char(roi_name), '[^A-Za-z0-9_-]', '_');

end
