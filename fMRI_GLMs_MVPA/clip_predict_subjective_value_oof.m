function [trial_prediction, prediction_table, fold_table] = ...
        clip_predict_subjective_value_oof(all_features, trial_image, ...
        trial_rating, num_folds, ridge_alpha, random_seed)
% Participant-specific out-of-fold ridge prediction at unique-image level.

[unique_image, ~, trial_to_unique] = unique(trial_image, 'sorted');
num_unique = numel(unique_image);
assert(num_unique >= num_folds, ...
    'Number of unique images is smaller than the number of folds.')

observed_value = accumarray(trial_to_unique, trial_rating, ...
    [num_unique,1], @mean, NaN);
features = double(all_features(unique_image, :));
assert(all(isfinite(observed_value)) && all(isfinite(features(:))), ...
    'Non-finite values found in the prediction input.')

previous_rng = rng;
restore_rng = onCleanup(@() rng(previous_rng));
rng(random_seed, 'twister');
partition = cvpartition(num_unique, 'KFold', num_folds);
predicted_value = NaN(num_unique,1);
fold_id = zeros(num_unique,1);
fold = (1:num_folds)';
train_n = zeros(num_folds,1);
test_n = zeros(num_folds,1);
train_rmse = NaN(num_folds,1);
validation_rmse = NaN(num_folds,1);
train_r = NaN(num_folds,1);
validation_r = NaN(num_folds,1);

for fold_index = 1:num_folds
    test_index = test(partition, fold_index);
    train_index = training(partition, fold_index);
    fold_id(test_index) = fold_index;

    [prediction_test, prediction_train] = fit_predict_ridge( ...
        features(train_index,:), observed_value(train_index), ...
        features(test_index,:), ridge_alpha);
    predicted_value(test_index) = prediction_test;
    train_n(fold_index) = nnz(train_index);
    test_n(fold_index) = nnz(test_index);
    train_rmse(fold_index) = sqrt(mean((prediction_train - ...
        observed_value(train_index)).^2));
    validation_rmse(fold_index) = sqrt(mean((prediction_test - ...
        observed_value(test_index)).^2));
    train_r(fold_index) = safe_correlation(prediction_train, ...
        observed_value(train_index));
    validation_r(fold_index) = safe_correlation(prediction_test, ...
        observed_value(test_index));
end

assert(all(isfinite(predicted_value)) && all(fold_id > 0), ...
    'Out-of-fold prediction is incomplete.')
trial_prediction = predicted_value(trial_to_unique);

prediction_table = table(unique_image, observed_value, predicted_value, ...
    fold_id, 'VariableNames', {'image_index','observed_subjective_value', ...
    'predicted_subjective_value','validation_fold'});
fold_table = table(fold, train_n, test_n, train_rmse, validation_rmse, ...
    train_r, validation_r);

clear restore_rng
end

function [prediction_test, prediction_train] = fit_predict_ridge( ...
        x_train, y_train, x_test, alpha)

mean_x = mean(x_train,1);
mean_y = mean(y_train);
x_train_centered = x_train - mean_x;
y_train_centered = y_train - mean_y;

num_train = size(x_train_centered,1);
dual_coefficient = (x_train_centered * x_train_centered' + ...
    alpha * eye(num_train)) \ y_train_centered;
weight = x_train_centered' * dual_coefficient;
prediction_train = x_train_centered * weight + mean_y;
prediction_test = (x_test - mean_x) * weight + mean_y;
end

function value = safe_correlation(x, y)
if std(x) > 0 && std(y) > 0
    value = corr(x, y, 'Type', 'Pearson');
else
    value = NaN;
end
end
