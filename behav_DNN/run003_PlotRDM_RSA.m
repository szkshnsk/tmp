function run003_PlotRDM_RSA
% Plot RDMs for the current CLIP and ConvNeXt feature files.

close all; clc

paths = behav_dnn_paths;
model_list = {'CLIP','CONV'};

data_I = readtable(fullfile(paths.datasets, ...
    'food.pics.database.value.xlsx'));
X = [data_I.protein_100g, data_I.fat_100g, data_I.carbs_100g];
mu = mean(X, 1, 'omitnan');
sd = std(X, 0, 1, 'omitnan');
X = (X - mu) ./ sd;

plot_rdm(get_DSM_Image(X), 1);
print(gcf, fullfile(paths.figures, 'fig_RDM_Nutrition.eps'), '-depsc');

for m = 1:numel(model_list)
    file_name = fullfile(paths.features, ...
        [model_list{m}, '_finalFeatures_norm.csv']);
    disp(file_name)

    data_A = read_dnn_feature_matrix(file_name); % images x features
    if size(data_A, 1) ~= height(data_I)
        error(['Image count mismatch: %s contains %d images, but the ', ...
            'attribute table contains %d.'], ...
            file_name, size(data_A, 1), height(data_I))
    end

    dsm_C = 1 - corr(data_A');
    plot_rdm(dsm_C, m + 1);
    print(gcf, fullfile(paths.figures, ...
        ['fig_RDM_', model_list{m}, '.eps']), '-depsc');
end

end

function plot_rdm(dsm, fig_id)

figure(fig_id)
mask = tril(true(size(dsm)), 1);
imagesc(dsm, 'AlphaData', mask)
axis square
set(gca, 'Color', [1 1 1], 'XTick', [], 'YTick', [])
colormap('hot')
clim([0,1])

end
