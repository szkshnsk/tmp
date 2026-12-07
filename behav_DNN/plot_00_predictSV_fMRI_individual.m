function plot_00_predictSV_fMRI_individual

close all; clc;

paths = behav_dnn_paths;

%%%%% 各種設定 %%%%%
data_dir = paths.prediction;
data_list = {'fMRI'};
model_list = {'CLIP','CONV'};

plot_clr = [1,0.5,0];
marker_clr = [0.6,0.6,0.6];

cnt_fig = 0;

for d = 1:numel(data_list)

    data_by_model = cell(1,numel(model_list));

    for m = 1:numel(model_list)
        f_name = fullfile(data_dir, ['scoreList_individual_', model_list{m}, '_', data_list{d}, '.csv']);
        disp(f_name)
        data_T = readtable(f_name);
        data_by_model{m} = data_T.val_corr_mean;
    end

    data_m = nan(1, numel(model_list));
    data_e = nan(1, numel(model_list));

    for m = 1:numel(model_list)
        y = data_by_model{m};
        data_m(m) = mean(y, 'omitnan');
        data_e(m) = std(y, 0, 'omitnan') / sqrt(sum(isfinite(y)));
    end

    cnt_fig = cnt_fig + 1;
    figure(cnt_fig)
    hold on
    bar(data_m, 'FaceColor', plot_clr, 'EdgeColor', plot_clr);
    for m = 1:numel(model_list)
        y = data_by_model{m};
        x = m + 0.3 * (rand(numel(y),1) - 0.5);
        plot(x, y, 'o', 'MarkerFaceColor', marker_clr, 'MarkerEdgeColor', marker_clr, 'MarkerSize', 5);
    end
    errorbar(1:numel(model_list), data_m, data_e, 'k.', 'LineWidth', 1)
    hold off
    xlim([0.5, numel(model_list) + 0.5])
    ylim([0,1])
    set(gca, 'XTick', 1:numel(model_list), 'XTickLabel', model_list)
    set(gca, 'YTick', [0,0.5,1])
    axis square

    fig_name = fullfile(paths.figures, ['fig_predictSV_', data_list{d}, '.eps']);
    print(gcf, fig_name, '-depsc');

end
