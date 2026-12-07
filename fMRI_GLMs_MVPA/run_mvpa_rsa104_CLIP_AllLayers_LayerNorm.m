function run_mvpa_rsa104_CLIP_AllLayers_LayerNorm
% Whole-brain searchlight RSA for six native post-LayerNorm CLIP features.
%
% Each CLIP layer is analysed independently (zero-order Spearman RSA),
% following run_mvpa_rsa000_SV. Only between-run trial pairs are used.
% Output order:
%   1: trunk_stem
%   2: trunk_stages_0
%   3: trunk_stages_1
%   4: trunk_stages_2
%   5: trunk_stages_3
%   6: finalFeatures_norm

close all; clc;

%%%%% Settings %%%%%
subs_list = arrayfun(@(x) sprintf('%03d', x), 1:31, ...
    'UniformOutput', false);
glm_name = 'glm_000_mvpa';
rsa_name = '104_CLIP_AllLayers_LayerNorm';
searchlight_radius_vox = 3;

layer_list = { ...
    'trunk_stem', ...
    'trunk_stages_0', ...
    'trunk_stages_1', ...
    'trunk_stages_2', ...
    'trunk_stages_3', ...
    'finalFeatures_norm'};
feature_file_list = strcat('CLIP_', layer_list, '.csv');

script_dir = fileparts(mfilename('fullpath'));
project_dir = fileparts(script_dir);
feature_dir = fullfile(project_dir, 'behav_DNN', ...
    'results_004_extractCLIPLayerNormActivation');
behavior_dir = fullfile(project_dir, 'data_behav');
fmri_dir = '/Volumes/mri_suzuki7/FOOD_MRI/derivatives';

assert(exist('cosmo_fmri_dataset', 'file') == 2, ...
    'CoSMoMVPA is not on the MATLAB path.')
assert(isfolder(fmri_dir), 'Derivatives directory not found: %s', fmri_dir)

%%%%% Load CLIP features %%%%%
feature_data = cell(numel(layer_list), 1);
for l = 1:numel(layer_list)
    feature_fn = fullfile(feature_dir, feature_file_list{l});
    assert(isfile(feature_fn), 'Feature file not found: %s', feature_fn)

    feature_table = readtable(feature_fn);
    feature_data{l} = table2array(feature_table);
    assert(isnumeric(feature_data{l}) && all(isfinite(feature_data{l}(:))), ...
        'Feature file must contain only finite numeric values: %s', feature_fn)

    fprintf('%d: %s (%d images x %d features)\n', l, layer_list{l}, ...
        size(feature_data{l}, 1), size(feature_data{l}, 2))
end

num_images = size(feature_data{1}, 1);
assert(all(cellfun(@(x) size(x, 1) == num_images, feature_data)), ...
    'CLIP feature files have inconsistent numbers of images.')

%%%%% Subject-level whole-brain RSA %%%%%
for s = 1:numel(subs_list)
    subs = subs_list{s};
    fprintf('\n********** sub-%s **********\n', subs)

    dir_sub = fullfile(fmri_dir, ['sub-', subs], 'glm_model', glm_name);
    dir_save = fullfile(dir_sub, ['rsa_', rsa_name]);
    if ~exist(dir_save, 'dir'), mkdir(dir_save); end

    %%%%% SPM and mask %%%%%
    spm_fn = fullfile(dir_sub, 'SPM.mat');
    mask_fn = fullfile(dir_sub, 'mask.nii');
    assert(isfile(spm_fn), 'SPM.mat not found: %s', spm_fn)
    assert(isfile(mask_fn), 'Mask file not found: %s', mask_fn)
    load(spm_fn, 'SPM')
    num_runs = numel(SPM.Sess);

    %%%%% Trial beta files %%%%%
    is_image_beta = ~cellfun('isempty', regexp(SPM.xX.name, ...
        'Sn\(\d+\)\s+Image_.*\*bf\(1\)$', 'once'));
    beta_fns = fullfile(dir_sub, {SPM.Vbeta(is_image_beta).fname})';
    assert(~isempty(beta_fns), 'No image beta files found in %s', spm_fn)
    assert(all(isfile(beta_fns)), ...
        'One or more image beta files are missing for sub-%s.', subs)

    %%%%% Trial information and layer features %%%%%
    rating_value = [];
    chunks = [];
    trial_features = cell(numel(layer_list), 1);

    for r = 1:num_runs
        behavior_fn = fullfile(behavior_dir, ['sub_', subs], ...
            sprintf('sub_%s_run_%d.csv', subs, r));
        assert(isfile(behavior_fn), 'Behavior file not found: %s', behavior_fn)
        behavior = readtable(behavior_fn);
        assert(all(ismember({'RatingValue', 'ImageName'}, ...
            behavior.Properties.VariableNames)), ...
            'RatingValue or ImageName is missing from %s', behavior_fn)

        image_index = behavior.ImageName;
        assert(isnumeric(image_index) && all(isfinite(image_index)) && ...
            all(image_index == round(image_index)) && ...
            all(image_index >= 1 & image_index <= num_images), ...
            'Invalid ImageName in %s', behavior_fn)

        rating_value = [rating_value; behavior.RatingValue]; %#ok<AGROW>
        chunks = [chunks; repmat(r, height(behavior), 1)]; %#ok<AGROW>
        for l = 1:numel(layer_list)
            trial_features{l} = [trial_features{l}; ...
                feature_data{l}(image_index, :)];
        end
    end

    assert(numel(beta_fns) == numel(rating_value), ...
        ['Number of image beta files (%d) does not match the number of ', ...
         'behavioral trials (%d) for sub-%s.'], ...
        numel(beta_fns), numel(rating_value), subs)

    % Match the original SV analysis: trials without a valid rating are
    % excluded, although rating magnitude is not a model in this analysis.
    exclude_trial = ~isfinite(rating_value) | rating_value == 0;
    keep_trial = ~exclude_trial;
    beta_fns = beta_fns(keep_trial);
    rating_value = rating_value(keep_trial);
    chunks = chunks(keep_trial);
    for l = 1:numel(layer_list)
        trial_features{l} = trial_features{l}(keep_trial, :);
    end
    assert(~isempty(beta_fns), 'No valid trials remain for sub-%s.', subs)

    %%%%% fMRI dataset %%%%%
    ds_cell = cell(numel(beta_fns), 1);
    for k = 1:numel(beta_fns)
        ds_cell{k} = cosmo_fmri_dataset(beta_fns{k}, 'mask', mask_fn);
    end
    ds = cosmo_stack(ds_cell, 1);
    ds.sa.targets = (1:numel(beta_fns))';
    ds.sa.chunks = chunks;
    ds = cosmo_remove_useless_data(ds);
    cosmo_check_dataset(ds);

    fprintf('Valid trials: %d; voxels: %d\n', ...
        size(ds.samples, 1), size(ds.samples, 2))

    %%%%% Cross-run target DSMs %%%%%
    run_mat = squareform(pdist(chunks(:), 'hamming'));
    n_trials = size(run_mat, 1);
    layer_dsms = cell(numel(layer_list), 1);
    for l = 1:numel(layer_list)
        layer_dsm = squareform(pdist(trial_features{l}, 'correlation'));
        layer_dsm(run_mat == 0) = NaN;
        layer_dsm(1:n_trials+1:end) = 0;
        layer_dsms{l} = layer_dsm;
    end

    %%%%% Searchlight neighborhood (shared across all layers) %%%%%
    nbrhood = cosmo_spherical_neighborhood(ds, ...
        'radius', searchlight_radius_vox);
    measure = @cosmo_target_dsm_corr_measure;

    %%%%% Independent RSA for each CLIP layer %%%%%
    output_files = cell(numel(layer_list), 1);
    for l = 1:numel(layer_list)
        fprintf('\nsub-%s, layer %d/%d: %s\n', subs, l, ...
            numel(layer_list), layer_list{l})

        measure_args = struct();
        measure_args.target_dsm = layer_dsms{l};
        measure_args.metric = 'correlation';
        measure_args.type = 'Spearman';
        measure_args.center_data = true;

        ds_sl = cosmo_searchlight(ds, nbrhood, measure, measure_args);

        % Fisher z transform, with clipping to avoid infinite values.
        ds_sl.samples = max(min(ds_sl.samples, 1-eps), -1+eps);
        ds_sl.samples = atanh(ds_sl.samples);

        output_files{l} = fullfile(dir_save, ...
            sprintf('searchlight_beta_%d.nii', l));
        cosmo_map2fmri(ds_sl, output_files{l});
    end

    %%%%% Save layer-to-output mapping and analysis settings %%%%%
    layer_index = (1:numel(layer_list))';
    layer_name = string(layer_list(:));
    feature_file = string(feature_file_list(:));
    output_file = string(output_files(:));
    manifest = table(layer_index, layer_name, feature_file, output_file);
    writetable(manifest, fullfile(dir_save, 'layer_manifest.csv'));

    save(fullfile(dir_save, 'RSA_settings.mat'), 'subs', 'glm_name', ...
        'rsa_name', 'layer_list', 'feature_file_list', ...
        'searchlight_radius_vox', 'num_images', 'rating_value', 'chunks', ...
        'output_files');
end

end
