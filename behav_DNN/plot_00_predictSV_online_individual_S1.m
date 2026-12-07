function plot_00_predictSV_online_individual_S1

close all; clc;

paths = behav_dnn_paths;

%%%%% 各種設定 %%%%%
data_dir = paths.prediction;
data_list = {'online1','online2'};
model_list = {'CLIP','CONV','RESNET','VGG16'};

grp_names = {'Obese','Lean'};
plot_clr = {[0,0.5,0],[1,0.5,0]}; % Obese, Lean
marker_clr = [0.6,0.6,0.6];

cnt_fig = 0;

for d = 1:numel(data_list)

    data_by_grp_model = cell(2, numel(model_list));

    for m = 1:numel(model_list)

        f_name = fullfile(data_dir, ['scoreList_individual_', model_list{m}, '_', data_list{d}, '.csv']);
        disp(f_name)

        data_T = readtable(f_name);
        y = data_T.val_corr_mean;
        is_lean = data_T.BMI < 25;

        % row 1: Obese, row 2: Lean
        data_by_grp_model{1,m} = y(~is_lean);
        data_by_grp_model{2,m} = y(is_lean);

    end

    for g = 1:numel(grp_names)

        data_m = nan(1, numel(model_list));
        data_e = nan(1, numel(model_list));

        for m = 1:numel(model_list)
            y = data_by_grp_model{g,m};
            data_m(m) = mean(y, 'omitnan');
            data_e(m) = std(y, 0, 'omitnan') / sqrt(sum(isfinite(y)));
        end

        cnt_fig = cnt_fig + 1;
        figure(cnt_fig)
        hold on
        bar(data_m, 'FaceColor', plot_clr{g}, 'EdgeColor', plot_clr{g});
        for m = 1:numel(model_list)
            y = data_by_grp_model{g,m};
            x = m + 0.3 * (rand(numel(y),1) - 0.5);
            plot(x, y, 'o', 'MarkerFaceColor', marker_clr, 'MarkerEdgeColor', marker_clr, 'MarkerSize', 5);
        end
        errorbar(data_m, data_e, 'k.', 'LineWidth', 1)
        hold off
        xlim([0.5, numel(model_list) + 0.5])
        ylim([0,1])
        set(gca, 'XTick', 1:numel(model_list))
        set(gca, 'YTick', [0,0.5,1])
        axis square

        fig_name = fullfile(paths.figures, ['fig_predictSV_', data_list{d}, '_', grp_names{g}, '_S1.eps']);
        print(gcf, fig_name, '-depsc');

    end

    % t検定
    %%%%% t検定: CLIP vs 他モデル %%%%%
    main_model_idx = 1; % CLIP

    fprintf('\n==============================\n')
    fprintf('Dataset: %s\n', data_list{d})
    fprintf('Main model: %s\n', model_list{main_model_idx})
    fprintf('==============================\n')

    for g = 1:numel(grp_names)

        y_mainModel = data_by_grp_model{g, main_model_idx};

        fprintf('\nGroup: %s\n', grp_names{g})
        fprintf('%-20s %5s %8s %10s %10s %10s\n', ...
            'Comparison', 'n', 'df', 't', 'p_raw', 'p_bonf')
        fprintf('%-20s %5s %8s %10s %10s %10s\n', ...
            '----------', '-', '--', '-', '-----', '------')

        for m = 2:numel(model_list)

            y_comparedModel = data_by_grp_model{g,m};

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

end
