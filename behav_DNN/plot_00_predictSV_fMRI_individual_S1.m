function plot_00_predictSV_fMRI_individual_S1

close all; clc;

paths = behav_dnn_paths;

%%%%% 各種設定 %%%%%
data_dir = paths.prediction;
data_list = {'fMRI'};
model_list = {'CLIP','CONV','RESNET','VGG16'};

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

    fig_name = fullfile(paths.figures, ['fig_predictSV_', data_list{d}, '_S1.eps']);
    print(gcf, fig_name, '-depsc');

    %%%%% t検定: CLIP vs 他モデル %%%%%
    main_model_idx = 1; % CLIP

    fprintf('\n==============================\n')
    fprintf('Dataset: %s\n', data_list{d})
    fprintf('Main model: %s\n', model_list{main_model_idx})
    fprintf('==============================\n')

    fprintf('%-20s %5s %8s %10s %10s %10s\n', ...
        'Comparison', 'n', 'df', 't', 'p_raw', 'p_bonf')
    fprintf('%-20s %5s %8s %10s %10s %10s\n', ...
        '----------', '-', '--', '-', '-----', '------')

    y_mainModel = data_by_model{main_model_idx};

    for m = 2:numel(model_list)

        y_comparedModel = data_by_model{m};

        idx_valid = isfinite(y_mainModel) & isfinite(y_comparedModel);
        if sum(idx_valid) < 2
            fprintf('%-20s %5d %8s %10s %10s %10s\n', ...
                [model_list{main_model_idx}, ' vs ', model_list{m}], ...
                sum(idx_valid), 'NA', 'NA', 'NA', 'NA')
            continue
        end
        z_main = fisher_z(y_mainModel(idx_valid));
        z_comp = fisher_z(y_comparedModel(idx_valid));
        [~, p_raw, ~, stats] = ttest(z_main, z_comp);
        p_bonf = min(p_raw * (numel(model_list) - 1), 1);

        fprintf('%-20s %5d %8.0f %10.3f %10.4f %10.4f\n', ...
            [model_list{main_model_idx}, ' vs ', model_list{m}], ...
            sum(idx_valid), stats.df, stats.tstat, p_raw, p_bonf)

    end

end
