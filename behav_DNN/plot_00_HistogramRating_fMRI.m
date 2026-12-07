function plot_00_HistogramRating_fMRI

close all; clc;

paths = behav_dnn_paths;

%%%%% 各種設定 %%%%%
list_data = {'fMRI'};
plot_clr = [1,0.5,0];

rating_edges = 0.5:1:4.5;
rating_ticks = 1:4;

for d = 1:numel(list_data)

    %%%%% データセットの読み込み %%%%%
    disp(['Dataset: ', list_data{d}])

    f_name = fullfile(paths.datasets, ['data_', list_data{d}], 'data_responses.csv');
    data_T = readtable(f_name);

    %%%%% 被験者ごとのヒストグラムを作成 %%%%%
    list_sub = unique(data_T.sub_ID);
    num_sub = numel(list_sub);

    data_ratio_all = nan(num_sub, numel(rating_ticks));

    for s = 1:num_sub

        idx_sub = data_T.sub_ID == list_sub(s);
        data_rating_sub = data_T.res_L(idx_sub);

        freq = histcounts(data_rating_sub, rating_edges);
        data_ratio_all(s,:) = freq / numel(data_rating_sub);

    end

    m_data = mean(data_ratio_all, 1);
    e_data = std(data_ratio_all, [], 1) / sqrt(num_sub);

    fig_id = 10 * d + 1;
    figure(fig_id)
    hold on
    bar(rating_ticks, m_data, 'EdgeColor', plot_clr, 'FaceColor', plot_clr);
    errorbar(rating_ticks, m_data, e_data, '.k', 'LineWidth', 1);
    hold off
    xlim([0.4 4.6])
    ylim([0, 0.4])
    set(gca, 'XTick', rating_ticks)
    set(gca, 'YTick', [0,0.2,0.4])
    axis square

    print(gcf, fullfile(paths.figures, ...
        ['fig_Hist_', list_data{d}, '.eps']), '-depsc');

end
