function paths = behav_dnn_paths
%BEHAV_DNN_PATHS Absolute project paths used by the behavioral DNN analyses.

paths.root = fileparts(mfilename('fullpath'));
paths.datasets = fullfile(paths.root, 'datasets');
paths.prediction = fullfile(paths.root, 'results_001_predictSubjectValue');
paths.features = fullfile(paths.root, 'results_002_extractActivation');
paths.figures = fullfile(paths.root, 'fig_eps');
paths.tables = fullfile(paths.root, 'results_matlab');

output_dirs = {paths.prediction, paths.features, paths.figures, paths.tables};
for i = 1:numel(output_dirs)
    if ~isfolder(output_dirs{i})
        mkdir(output_dirs{i});
    end
end

end
