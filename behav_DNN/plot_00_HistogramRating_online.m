function plot_00_HistogramRating_online

close all; clc;

paths = behav_dnn_paths;

%%%%% 各種設定 %%%%%
list_data = {'online1','online2'};
grp_names = {'Obese','Lean'};
grp_clr = {[0,0.5,0],[1,0.5,0]}; % Obese, Lean

rating_edges = 0.5:1:8.5;
rating_ticks = 1:8;

for d = 1:numel(list_data)

    %%%%% データセットの読み込み %%%%%
    disp(['Dataset: ', list_data{d}])

    f_name = fullfile(paths.datasets, ['data_', list_data{d}], 'data_responses.csv');
    data_T = readtable(f_name);
    is_lean = data_T.BMI < 25;

    for g = 1:numel(grp_names)

        if g == 1
            idx_grp = ~is_lean; % Obese
        else
            idx_grp = is_lean;  % Lean
        end

        %%%%% グループごとのデータを抽出 %%%%%
        data_T_grp = data_T(idx_grp,:);
        list_sub = unique(data_T_grp.sub_ID);
        num_sub = numel(list_sub);

        data_ratio_all = nan(num_sub, numel(rating_ticks));

        for s = 1:num_sub

            idx_sub = data_T_grp.sub_ID == list_sub(s);
            data_rating_sub = data_T_grp.res_L(idx_sub);

            freq = histcounts(data_rating_sub, rating_edges);
            data_ratio_all(s,:) = freq / numel(data_rating_sub);

        end

        m_data = mean(data_ratio_all, 1);
        e_data = std(data_ratio_all, [], 1) / sqrt(num_sub);

        fig_id = 10 * d + g;
        figure(fig_id)
        hold on
        bar(rating_ticks, m_data, 'EdgeColor', grp_clr{g}, 'FaceColor', grp_clr{g});
        errorbar(rating_ticks, m_data, e_data, '.k', 'LineWidth', 1);
        hold off
        xlim([0.4 8.6])
        ylim([0, 0.3])
        set(gca, 'XTick', rating_ticks)
        set(gca, 'YTick', [0,0.1,0.2,0.3])
        axis square

        print(gcf, fullfile(paths.figures, ...
            ['fig_Hist_', list_data{d}, '_', grp_names{g}, '.eps']), ...
            '-depsc');

    end
end
