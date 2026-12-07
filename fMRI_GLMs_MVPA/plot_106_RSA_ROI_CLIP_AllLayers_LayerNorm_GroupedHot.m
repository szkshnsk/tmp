function plot_106_RSA_ROI_CLIP_AllLayers_LayerNorm_GroupedHot
% Plot LayerNorm CLIP-layer ROI RSA by anatomical pathway group.
%
% Input:
%   results_108_CLIP_AllLayers_LayerNorm_CLIPPredValue_ROIs/
%     roi_rsa_CLIP_AllLayers_LayerNorm_CLIPPredValue_all_subjects.csv
%
% The six CLIP layers, CLIP-predicted subjective value, and participants'
% actual subjective value are plotted along the x-axis. Left- and
% right-hemisphere Fisher-z values are averaged within participant before
% conversion back to Spearman's rho. Curves show the across-participant
% mean rho +/- SEM. Each panel overlays the ROIs in one anatomical group.
% ROI colors are equally spaced from black to orange in MATLAB's hot map.
% Legends, grid lines, and group-boundary lines are intentionally omitted.

close all

script_dir = fileparts(mfilename('fullpath'));
output_dir = fullfile(script_dir, ...
    'figures_ROI_CLIP_AllLayers_LayerNorm_GroupedHot');
figure_dir = fullfile(output_dir, 'panels_grouped_hot');
if ~isfolder(output_dir), mkdir(output_dir); end
if ~isfolder(figure_dir), mkdir(figure_dir); end

% Reuse the validated bilateral averaging and inferential-statistics code.
% Its ROI-specific figure output is disabled here; the tables and MAT file
% are retained alongside the grouped figures for reproducibility.
plot_106_RSA_ROI_CLIP_AllLayers_LayerNorm([], output_dir, false, []);
results_file = fullfile(output_dir, ...
    'ROI_RSA_CLIP_AllLayers_LayerNorm_bilateral_results.mat');
assert(isfile(results_file), ...
    'Expected bilateral result file was not created: %s', results_file)

loaded = load(results_file, 'roi_table', 'series_manifest', ...
    'mean_rho', 'sem_rho');
roi_table = loaded.roi_table;
series_manifest = loaded.series_manifest;
mean_rho = loaded.mean_rho;
sem_rho = loaded.sem_rho;

groups = struct( ...
    'key', { ...
        'early_visual', ...
        'ventral_visual', ...
        'dorsal_visual', ...
        'ventral_downstream', ...
        'dorsal_downstream', ...
        'dorsal_frontal_and_prefrontal'}, ...
    'title', { ...
        'Early visual', ...
        'Ventral visual', ...
        'Dorsal visual', ...
        'Ventral downstream', ...
        'Dorsal downstream', ...
        'Dorsal frontal & prefrontal'}, ...
    'rois', { ...
        {'Wang_V1','Wang_V2','Wang_V3'}, ...
        {'Wang_hV4','Wang_VO','Wang_PHC','Wang_LO'}, ...
        {'BN_Dorsal_V5_MTplus','Wang_V3B', ...
            'Wang_V3A','Wang_IPS0_1'}, ...
        {'BN_Ventral_ITG','BN_Ventral_FuG', ...
            'BN_Ventral_PhG','BN_Ventral_TemporalPole'}, ...
        {'BN_Dorsal_SPL','BN_Dorsal_Angular','BN_Dorsal_IPL', ...
            'BN_Dorsal_TPJ_pSTS','BN_Dorsal_Precuneus'}, ...
        {'BN_Dorsal_A6cdl','BN_PFC_vmPFC_OFC','BN_PFC_vlPFC', ...
            'BN_PFC_dlPFC','BN_PFC_dmPFC_ACC', ...
            'BN_PFC_frontopolar'}});

plot_line_width = 1;
marker_size = 5;
cap_size = 3;
font_name = 'Arial';
font_size = 9;
y_axis_lower_limit = -0.001;
y_axis_padding = 1.08;

upper_extent = mean_rho + sem_rho;
finite_upper = upper_extent(isfinite(upper_extent));
if isempty(finite_upper)
    y_axis_upper_limit = 0.01;
else
    y_axis_upper_limit = max(0.01, max(finite_upper) * y_axis_padding);
end

x = 1:height(series_manifest);
series_labels = make_series_labels(series_manifest.layer_name);
color_table = table();

for group_index = 1:numel(groups)
    requested_rois = string(groups(group_index).rois(:));
    [found, roi_rows] = ismember(requested_rois, roi_table.roi);
    assert(all(found), 'ROI missing from bilateral results: %s', ...
        strjoin(requested_rois(~found), ', '))

    roi_colors = truncated_hot(numel(roi_rows));
    fig = figure('Color', 'w');
    ax = axes(fig); %#ok<LAXES>
    hold(ax, 'on')

    for roi_index = 1:numel(roi_rows)
        row = roi_rows(roi_index);
        errorbar(ax, x, mean_rho(row,:), sem_rho(row,:), 'o-', ...
            'Color', roi_colors(roi_index,:), ...
            'MarkerFaceColor', roi_colors(roi_index,:), ...
            'MarkerEdgeColor', roi_colors(roi_index,:), ...
            'LineWidth', plot_line_width, 'MarkerSize', marker_size, ...
            'CapSize', cap_size);

        color_row = table(string(groups(group_index).key), ...
            string(groups(group_index).title), requested_rois(roi_index), ...
            roi_colors(roi_index,1), roi_colors(roi_index,2), ...
            roi_colors(roi_index,3), ...
            'VariableNames', {'group','group_title','roi','red','green', ...
            'blue'});
        color_table = [color_table; color_row]; %#ok<AGROW>
    end

    xlim(ax, [0.5, numel(x) + 0.5])
    ylim(ax, [y_axis_lower_limit, y_axis_upper_limit])
    xticks(ax, x)
    xticklabels(ax, series_labels)
    xtickangle(ax, 45)
    ylabel(ax, 'Mean Spearman rho +/- SEM')
    title(ax, groups(group_index).title, 'FontWeight', 'bold')
    grid(ax, 'off')
    box(ax, 'off')
    ax.FontName = font_name;
    ax.FontSize = font_size;
    ax.TickLabelInterpreter = 'none';

    figure_name = sprintf( ...
        '%02d_%s_CLIP_AllLayers_LayerNorm_GroupedHot.eps', ...
        group_index, groups(group_index).key);
    print(fig, fullfile(figure_dir, figure_name), '-depsc');
    close(fig)
end

color_csv = fullfile(output_dir, ...
    'ROI_RSA_CLIP_AllLayers_LayerNorm_GroupedHot_color_mapping.csv');
color_xlsx = fullfile(output_dir, ...
    'ROI_RSA_CLIP_AllLayers_LayerNorm_GroupedHot_color_mapping.xlsx');
writetable(color_table, color_csv);
writetable(color_table, color_xlsx, 'Sheet', 'colors', ...
    'WriteMode', 'overwritesheet');

fprintf('Saved %d grouped EPS figures: %s\n', numel(groups), figure_dir)
fprintf('Saved ROI color mapping: %s\n', color_csv)

end


function colors = truncated_hot(num_colors)
% Equally spaced samples from exact black to orange in MATLAB's hot map.

assert(num_colors >= 1 && num_colors == round(num_colors), ...
    'num_colors must be a positive integer.')
full_map = hot(1024);
full_map(1,:) = [0 0 0];
target_orange = [1 0.5 0];
[~, orange_index] = min(sum((full_map - target_orange) .^ 2, 2));
indices = round(linspace(1, orange_index, num_colors));
colors = full_map(indices,:);
colors(1,:) = [0 0 0];
if num_colors > 1
    colors(end,:) = target_orange;
end

end


function labels = make_series_labels(series_names)

labels = string(series_names);
labels = strrep(labels, 'trunk_stem', 'stem');
labels = strrep(labels, 'trunk_stages_', 'stage');
labels = strrep(labels, 'finalFeatures_norm', 'final');
labels = strrep(labels, 'CLIP_predicted_subjective_value', ...
    'predicted SV');
labels(labels == "SV") = "actual SV";

end
