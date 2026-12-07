function data_A = read_dnn_feature_matrix(file_name)
%READ_DNN_FEATURE_MATRIX Read a numeric images-by-features CSV file.

if ~isfile(file_name)
    error('Feature file not found: %s', file_name)
end

data_T = readtable(file_name, 'VariableNamingRule', 'preserve');
if width(data_T) == 0 || height(data_T) < 2
    error('Feature file is empty or contains fewer than two images: %s', file_name)
end

is_numeric = varfun(@isnumeric, data_T, 'OutputFormat', 'uniform');
if ~all(is_numeric)
    error(['Feature CSV must contain numeric feature columns only. ', ...
        'Regenerate it with run_002_extractActivationPattern.ipynb: %s'], ...
        file_name)
end

data_A = table2array(data_T);
if any(~isfinite(data_A), 'all')
    error('Feature file contains NaN or Inf values: %s', file_name)
end

end
