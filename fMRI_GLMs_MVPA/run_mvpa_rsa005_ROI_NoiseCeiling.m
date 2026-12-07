function run_mvpa_rsa005_ROI_NoiseCeiling
% Estimate ROI-RSA noise ceilings and express model fits relative to them.
%
% This implements the Spearman-correlation noise ceiling described by
% Nili et al. (2014), PLoS Comput Biol 10:e1003553:
%   upper bound = correlation of each subject RDM with the group-mean RDM
%   lower bound = correlation of each subject RDM with the leave-one-out
%                 group-mean RDM
% For Spearman RSA, subject RDMs are rank-transformed before averaging.
%
% Important implementation details for the present FoodMRI analysis:
%   * neural dissimilarity is correlation distance after voxel-wise
%     centering across trials, matching the existing ROI RSA scripts;
%   * only between-run image pairs are used;
%   * exactly the same image pairs are used in every subject;
%   * repeated presentations of an image pair are averaged within subject;
%   * left and right results are Fisher-z averaged within subject, matching
%     plot_05_RSA_ROI_Pathway.m;
%   * the CLIP|ConvNeXt partial correlation uses a ceiling computed after
%     regressing the ranked ConvNeXt RDM from every neural RDM;
%   * all model fits are recomputed on the common pair set. Existing RSA
%     correlations must not be divided by this ceiling because they were
%     estimated from subject-specific pair sets.
%
% Output (results_005_ROI_NoiseCeiling/):
%   ROI_RSA_noise_ceiling_bilateral.csv
%   ROI_RSA_noise_ceiling_unilateral.csv
%   ROI_RSA_noise_ceiling_subject_values.csv
%   ROI_RSA_noise_ceiling.xlsx
%   ROI_RSA_noise_ceiling_results.mat
%   ROI_RSA_noise_ceiling_manuscript.md
%   cache/sub-XXX_neural_rdms.mat
%
% Primary relative quantity:
%   fraction_of_upper_ceiling = mean model rho / upper noise ceiling
% Both upper- and lower-bound normalizations are saved. Ratios can exceed
% 1 because both numerator and ceiling are estimates. The cited paper
% displays the raw model correlation together with a ceiling interval; it
% does not require division by a ceiling bound.

close all; clc;

%% User settings

subjects = arrayfun(@(x) sprintf('%03d', x), 1:31, ...
    'UniformOutput', false);
glm_name = 'glm_000_mvpa';
derivatives_dir = '/Volumes/mri_suzuki7/FOOD_MRI/derivatives';

% Keep true to reproduce the trial exclusion in the current ROI scripts.
exclude_missing_ratings = true;
force_recompute_cache = false;

% Main manuscript models plus all six CLIP layers. The final layer is
% deliberately retained as CLIP_finalFeatures_norm so the AllLayers output
% can be filtered without relying on the separate "CLIP" row.
clip_layer_names = [ ...
    "trunk_stem"; ...
    "trunk_stages_0"; ...
    "trunk_stages_1"; ...
    "trunk_stages_2"; ...
    "trunk_stages_3"; ...
    "finalFeatures_norm"];
model_names = ["CLIP"; "CONV"; "CLIP_partialCONV"; "SV"; ...
    "CLIP_" + clip_layer_names];

%% Paths and dependencies

script_dir = fileparts(mfilename('fullpath'));
project_dir = fileparts(script_dir);
behavior_dir = fullfile(project_dir, 'data_behav');
feature_dir = fullfile(project_dir, 'behav_DNN', ...
    'results_002_extractActivation');
roi_dir = fullfile(script_dir, 'atlas', 'roi_recommended');
roi_manifest_file = fullfile(roi_dir, 'roi_manifest.csv');
roi_settings_file = fullfile(roi_dir, 'roi_settings.mat');
roi_mask_dir = fullfile(roi_dir, 'common_masks');
output_dir = fullfile(script_dir, 'results_005_ROI_NoiseCeiling');
cache_dir = fullfile(output_dir, 'cache');
if ~isfolder(output_dir), mkdir(output_dir); end
if ~isfolder(cache_dir), mkdir(cache_dir); end

assert(exist('spm_vol', 'file') == 2, 'SPM is not on the MATLAB path.')
assert(exist('cosmo_fmri_dataset', 'file') == 2, ...
    'CoSMoMVPA is not on the MATLAB path.')
assert(exist('pdist', 'file') == 2 && exist('tiedrank', 'file') == 2, ...
    'Statistics and Machine Learning Toolbox is required.')
assert(isfolder(derivatives_dir), ...
    'Derivatives directory not found: %s', derivatives_dir)
assert(isfile(roi_manifest_file), ...
    'ROI manifest not found: %s', roi_manifest_file)
assert(isfile(roi_settings_file), ...
    'ROI settings not found: %s', roi_settings_file)

%% ROI and feature definitions

roi_manifest = readtable(roi_manifest_file, 'TextType', 'string');
required_roi_vars = {'roi_index','roi','atlas','family','hemisphere', ...
    'stage','nvox_common'};
assert(all(ismember(required_roi_vars, ...
    roi_manifest.Properties.VariableNames)), ...
    'Required columns are missing from %s.', roi_manifest_file)
roi_settings = load(roi_settings_file, 'min_voxels', 'min_coverage');
min_voxels = roi_settings.min_voxels;
min_coverage = roi_settings.min_coverage;

num_rois = height(roi_manifest);
roi_mask_files = strings(num_rois, 1);
for r = 1:num_rois
    roi_mask_files(r) = fullfile(roi_mask_dir, roi_manifest.roi(r) + ".nii");
end
assert(all(isfile(roi_mask_files)), 'One or more ROI masks are missing.')

clip_file = fullfile(feature_dir, 'CLIP_finalFeatures_norm.csv');
conv_file = fullfile(feature_dir, 'CONV_finalFeatures_norm.csv');
assert(isfile(clip_file), 'Feature file not found: %s', clip_file)
assert(isfile(conv_file), 'Feature file not found: %s', conv_file)
clip_features = table2array(readtable(clip_file));
conv_features = table2array(readtable(conv_file));
assert(isnumeric(clip_features) && isnumeric(conv_features) && ...
    all(isfinite(clip_features(:))) && all(isfinite(conv_features(:))), ...
    'Feature matrices must be finite numeric matrices.')
assert(size(clip_features, 1) == size(conv_features, 1), ...
    'CLIP and ConvNeXt contain different numbers of images.')
num_images = size(clip_features, 1);

clip_layer_features = cell(numel(clip_layer_names), 1);
for layer_index = 1:numel(clip_layer_names)
    layer_file = fullfile(feature_dir, ...
        'CLIP_' + clip_layer_names(layer_index) + '.csv');
    assert(isfile(layer_file), 'Feature file not found: %s', layer_file)
    clip_layer_features{layer_index} = table2array(readtable(layer_file));
    assert(isnumeric(clip_layer_features{layer_index}) && ...
        size(clip_layer_features{layer_index},1) == num_images && ...
        all(isfinite(clip_layer_features{layer_index}(:))), ...
        'Invalid CLIP layer feature matrix: %s', layer_file)
end

%% Read trial metadata and determine a common cross-run pair set

num_subjects = numel(subjects);
subject_info = cell(num_subjects, 1);
available_pair_keys = cell(num_subjects, 1);

fprintf('Reading trial metadata and finding common image pairs...\n')
for s = 1:num_subjects
    subject_info{s} = read_subject_info(subjects{s}, derivatives_dir, ...
        glm_name, behavior_dir, exclude_missing_ratings, num_images);
    available_pair_keys{s} = unique(make_trial_pair_keys( ...
        subject_info{s}.image_ids, subject_info{s}.chunks, num_images));
end

common_pair_keys = available_pair_keys{1};
for s = 2:num_subjects
    common_pair_keys = intersect(common_pair_keys, ...
        available_pair_keys{s}, 'sorted');
end
assert(numel(common_pair_keys) >= 100, [ ...
    'Only %d common cross-run image pairs remain. Check behavioral ', ...
    'files and trial exclusions before estimating a noise ceiling.'], ...
    numel(common_pair_keys))
[pair_image_1, pair_image_2] = decode_pair_keys( ...
    common_pair_keys, num_images);
num_pairs = numel(common_pair_keys);
fprintf('Using %d identical cross-run image pairs in all %d subjects.\n', ...
    num_pairs, num_subjects)

pair_table = table(common_pair_keys, pair_image_1, pair_image_2, ...
    'VariableNames', {'pair_key','image_1','image_2'});
writetable(pair_table, fullfile(output_dir, 'common_image_pairs.csv'));

%% Extract or load neural RDMs

% Dimensions: pair x subject x unilateral ROI.
neural_rdms = NaN(num_pairs, num_subjects, num_rois, 'single');
sv_rdms = NaN(num_pairs, num_subjects, 'single');

for s = 1:num_subjects
    subject = subjects{s};
    cache_file = fullfile(cache_dir, ...
        sprintf('sub-%s_neural_rdms.mat', subject));
    use_cache = false;
    if isfile(cache_file) && ~force_recompute_cache
        cache = load(cache_file, 'subject_neural_rdms', ...
            'subject_sv_rdm', 'cached_pair_keys', 'cached_roi_names');
        required_cache_fields = {'subject_neural_rdms','subject_sv_rdm', ...
            'cached_pair_keys','cached_roi_names'};
        use_cache = all(isfield(cache, required_cache_fields)) && ...
            isequal(cache.cached_pair_keys, common_pair_keys) && ...
            isequal(cache.cached_roi_names, roi_manifest.roi) && ...
            isequal(size(cache.subject_neural_rdms), ...
                [num_pairs, num_rois]);
    end

    if use_cache
        fprintf('sub-%s: loading cached neural RDMs.\n', subject)
        neural_rdms(:,s,:) = reshape(cache.subject_neural_rdms, ...
            num_pairs, 1, num_rois);
        sv_rdms(:,s) = cache.subject_sv_rdm;
        continue
    end

    fprintf('\nsub-%s: extracting neural RDMs (%d ROIs)...\n', ...
        subject, num_rois)
    info = subject_info{s};
    [trial_i, trial_j, pair_group] = select_common_trial_pairs( ...
        info.image_ids, info.chunks, common_pair_keys, num_images);

    % Average subjective-value distances for repeated instances of the
    % same image pair. This is the subject-specific SV model RDM.
    sv_distance = abs(info.ratings(trial_i) - info.ratings(trial_j));
    subject_sv_rdm = accumarray(pair_group, sv_distance, ...
        [num_pairs, 1], @mean, NaN);
    assert(all(isfinite(subject_sv_rdm)), ...
        'Incomplete SV RDM for sub-%s.', subject)

    dataset_parts = cell(numel(info.beta_files), 1);
    for k = 1:numel(info.beta_files)
        dataset_parts{k} = cosmo_fmri_dataset(info.beta_files{k}, ...
            'mask', info.mask_file);
    end
    dataset = cosmo_stack(dataset_parts, 1);
    dataset.sa.targets = (1:numel(info.beta_files))';
    dataset.sa.chunks = info.chunks;
    dataset = cosmo_remove_useless_data(dataset);
    cosmo_check_dataset(dataset);

    subject_mask_header = spm_vol(info.mask_file);
    dataset_linear_indices = sub2ind(subject_mask_header.dim, ...
        dataset.fa.i, dataset.fa.j, dataset.fa.k);
    subject_neural_rdms = NaN(num_pairs, num_rois, 'single');

    for r = 1:num_rois
        roi_file = char(roi_mask_files(r));
        roi_header = spm_vol(roi_file);
        assert_same_geometry(subject_mask_header, roi_header, roi_file)
        roi_volume = spm_read_vols(roi_header) > 0;
        selector = roi_volume(dataset_linear_indices);
        nvox = nnz(selector);
        coverage = nvox / roi_manifest.nvox_common(r);
        assert(nvox >= min_voxels && coverage >= min_coverage, ...
            'ROI %s is unusable in sub-%s (%d voxels, %.1f%% coverage).', ...
            roi_manifest.roi(r), subject, nvox, 100 * coverage)

        % Matches center_data=true in cosmo_target_dsm_corr_measure.
        samples = double(dataset.samples(:, selector));
        samples = samples - mean(samples, 1);
        trial_dsm = squareform(pdist(samples, 'correlation'));
        selected_distances = trial_dsm(sub2ind(size(trial_dsm), ...
            trial_i, trial_j));
        roi_vector = accumarray(pair_group, selected_distances, ...
            [num_pairs, 1], @mean, NaN);
        assert(all(isfinite(roi_vector)), ...
            'Non-finite neural RDM entries: sub-%s, ROI %s.', ...
            subject, roi_manifest.roi(r))
        subject_neural_rdms(:,r) = single(roi_vector);
    end

    cached_pair_keys = common_pair_keys;
    cached_roi_names = roi_manifest.roi;
    save(cache_file, 'subject_neural_rdms', 'subject_sv_rdm', ...
        'cached_pair_keys', 'cached_roi_names', 'subject', ...
        'exclude_missing_ratings', '-v7.3');
    neural_rdms(:,s,:) = reshape(subject_neural_rdms, ...
        num_pairs, 1, num_rois);
    sv_rdms(:,s) = single(subject_sv_rdm);
end

assert(all(isfinite(neural_rdms(:))), 'Neural RDM array is incomplete.')

%% Model RDMs on the identical image-pair set

clip_dsm = model_pair_distances(clip_features, pair_image_1, pair_image_2);
conv_dsm = model_pair_distances(conv_features, pair_image_1, pair_image_2);
clip_layer_dsms = NaN(num_pairs, numel(clip_layer_names));
for layer_index = 1:numel(clip_layer_names)
    clip_layer_dsms(:,layer_index) = model_pair_distances( ...
        clip_layer_features{layer_index}, pair_image_1, pair_image_2);
end

% Pair x subject x model. Fixed image models are repeated across subjects.
model_rdms = NaN(num_pairs, num_subjects, numel(model_names));
for s = 1:num_subjects
    model_rdms(:,s,model_names == "CLIP") = clip_dsm;
    model_rdms(:,s,model_names == "CONV") = conv_dsm;
    model_rdms(:,s,model_names == "CLIP_partialCONV") = clip_dsm;
    model_rdms(:,s,model_names == "SV") = double(sv_rdms(:,s));
    for layer_index = 1:numel(clip_layer_names)
        model_rdms(:,s,model_names == ...
            "CLIP_" + clip_layer_names(layer_index)) = ...
            clip_layer_dsms(:,layer_index);
    end
end

%% Unilateral ceiling and model fits

num_models = numel(model_names);
upper_subject = NaN(num_rois, num_subjects, num_models);
lower_subject = NaN(num_rois, num_subjects, num_models);
model_rho = NaN(num_rois, num_subjects, num_models);
partial_model_index = find(model_names == "CLIP_partialCONV");
nuisance_rank = tiedrank(conv_dsm);
nuisance_design = [nuisance_rank, ones(num_pairs,1)];

for r = 1:num_rois
    brain = double(neural_rdms(:,:,r));
    ranked_brain = rank_columns(brain);
    group_mean = mean(ranked_brain, 2);
    residual_brain = ranked_brain - nuisance_design * ...
        (nuisance_design \ ranked_brain);
    residual_group_mean = mean(residual_brain, 2);
    for s = 1:num_subjects
        base_upper = corr(ranked_brain(:,s), group_mean);
        loo_mean = mean(ranked_brain(:,setdiff(1:num_subjects, s)), 2);
        base_lower = corr(ranked_brain(:,s), loo_mean);
        upper_subject(r,s,:) = base_upper;
        lower_subject(r,s,:) = base_lower;

        % A partial correlation must be compared with a ceiling in the
        % same nuisance-residualized space, not with the zero-order ceiling.
        upper_subject(r,s,partial_model_index) = corr( ...
            residual_brain(:,s), residual_group_mean);
        residual_loo_mean = mean(residual_brain(:, ...
            setdiff(1:num_subjects, s)), 2);
        lower_subject(r,s,partial_model_index) = corr( ...
            residual_brain(:,s), residual_loo_mean);

        for m = 1:num_models
            target = model_rdms(:,s,m);
            if model_names(m) == "CLIP_partialCONV"
                model_rho(r,s,m) = spearman_partial( ...
                    brain(:,s), target, conv_dsm);
            else
                model_rho(r,s,m) = corr(brain(:,s), target, ...
                    'Type', 'Spearman');
            end
        end
    end
end

unilateral_table = make_unilateral_table(roi_manifest, subjects, ...
    upper_subject, lower_subject, model_names, model_rho);
writetable(unilateral_table, fullfile(output_dir, ...
    'ROI_RSA_noise_ceiling_unilateral.csv'));

%% Bilateral combination after Fisher transformation

[bilateral_manifest, left_rows, right_rows] = ...
    make_bilateral_manifest(roi_manifest);
num_bilateral = height(bilateral_manifest);

bilateral_upper_subject = NaN(num_bilateral, num_subjects, num_models);
bilateral_lower_subject = NaN(num_bilateral, num_subjects, num_models);
bilateral_model_rho = NaN(num_bilateral, num_subjects, num_models);
for m = 1:num_models
    bilateral_upper_subject(:,:,m) = fisher_average( ...
        upper_subject(left_rows,:,m), upper_subject(right_rows,:,m));
    bilateral_lower_subject(:,:,m) = fisher_average( ...
        lower_subject(left_rows,:,m), lower_subject(right_rows,:,m));
    bilateral_model_rho(:,:,m) = fisher_average( ...
        model_rho(left_rows,:,m), model_rho(right_rows,:,m));
end

bilateral_table = make_bilateral_summary(bilateral_manifest, ...
    model_names, bilateral_model_rho, bilateral_lower_subject, ...
    bilateral_upper_subject, num_pairs);
subject_table = make_subject_table(bilateral_manifest, subjects, ...
    model_names, bilateral_model_rho, bilateral_lower_subject, ...
    bilateral_upper_subject);

bilateral_csv = fullfile(output_dir, ...
    'ROI_RSA_noise_ceiling_bilateral.csv');
subject_csv = fullfile(output_dir, ...
    'ROI_RSA_noise_ceiling_subject_values.csv');
excel_file = fullfile(output_dir, 'ROI_RSA_noise_ceiling.xlsx');
writetable(bilateral_table, bilateral_csv);
writetable(subject_table, subject_csv);
writetable(bilateral_table, excel_file, 'Sheet', 'bilateral_summary');
writetable(subject_table, excel_file, 'Sheet', 'subject_values');
writetable(unilateral_table, excel_file, 'Sheet', 'unilateral_values');

settings = struct( ...
    'method', 'Nili et al. 2014 Spearman noise ceiling', ...
    'doi', '10.1371/journal.pcbi.1003553', ...
    'pair_selection', 'common cross-run image pairs', ...
    'exclude_identical_images', true, ...
    'repeated_pair_handling', 'mean within subject', ...
    'hemisphere_combination', 'mean after Fisher transformation', ...
    'partial_ceiling', 'nuisance-residualized neural RDM ceiling', ...
    'primary_relative_measure', 'mean_rho / upper_noise_ceiling', ...
    'exclude_missing_ratings', exclude_missing_ratings, ...
    'num_pairs', num_pairs, ...
    'num_subjects', num_subjects);
save(fullfile(output_dir, 'ROI_RSA_noise_ceiling_results.mat'), ...
    'bilateral_table', 'subject_table', 'unilateral_table', ...
    'bilateral_manifest', 'roi_manifest', 'model_names', ...
    'common_pair_keys', 'pair_image_1', 'pair_image_2', ...
    'bilateral_model_rho', 'bilateral_lower_subject', ...
    'bilateral_upper_subject', 'settings', '-v7.3');

write_manuscript_markdown(fullfile(output_dir, ...
    'ROI_RSA_noise_ceiling_manuscript.md'), bilateral_table, ...
    model_names, num_subjects, num_pairs);

fprintf('\nNoise-ceiling analysis completed.\n')
fprintf('Bilateral summary: %s\n', bilateral_csv)
fprintf('Manuscript-ready values: %s\n', fullfile(output_dir, ...
    'ROI_RSA_noise_ceiling_manuscript.md'))

end

%% Local functions

function info = read_subject_info(subject, derivatives_dir, glm_name, ...
        behavior_dir, exclude_missing_ratings, num_images)

subject_dir = fullfile(derivatives_dir, ['sub-', subject], ...
    'glm_model', glm_name);
spm_file = fullfile(subject_dir, 'SPM.mat');
mask_file = fullfile(subject_dir, 'mask.nii');
assert(isfile(spm_file), 'SPM.mat not found: %s', spm_file)
assert(isfile(mask_file), 'Mask not found: %s', mask_file)
loaded = load(spm_file, 'SPM');
SPM = loaded.SPM;
is_image_beta = ~cellfun('isempty', regexp(SPM.xX.name, ...
    'Sn\(\d+\)\s+Image_.*\*bf\(1\)$', 'once'));
beta_files = fullfile(subject_dir, {SPM.Vbeta(is_image_beta).fname})';
assert(all(isfile(beta_files)), 'Missing beta image(s) for sub-%s.', subject)

ratings = [];
image_ids = [];
chunks = [];
for run_index = 1:numel(SPM.Sess)
    behavior_file = fullfile(behavior_dir, ['sub_', subject], ...
        sprintf('sub_%s_run_%d.csv', subject, run_index));
    assert(isfile(behavior_file), 'Behavior file not found: %s', behavior_file)
    behavior = readtable(behavior_file);
    assert(all(ismember({'RatingValue','ImageName'}, ...
        behavior.Properties.VariableNames)), ...
        'RatingValue or ImageName missing from %s.', behavior_file)
    ratings = [ratings; behavior.RatingValue]; %#ok<AGROW>
    image_ids = [image_ids; behavior.ImageName]; %#ok<AGROW>
    chunks = [chunks; repmat(run_index, height(behavior), 1)]; %#ok<AGROW>
end

assert(numel(beta_files) == numel(ratings), ...
    'Beta/trial count mismatch for sub-%s.', subject)
assert(all(isfinite(image_ids)) & all(image_ids == round(image_ids)) & ...
    all(image_ids >= 1 & image_ids <= num_images), ...
    'Invalid ImageName values for sub-%s.', subject)

valid = true(size(ratings));
if exclude_missing_ratings
    valid = isfinite(ratings) & ratings ~= 0;
end
beta_files = beta_files(valid);
ratings = ratings(valid);
image_ids = image_ids(valid);
chunks = chunks(valid);
assert(all(isfinite(ratings)), ...
    'Non-finite ratings remain for sub-%s.', subject)

info = struct('subject', subject, 'subject_dir', subject_dir, ...
    'mask_file', mask_file, 'beta_files', {beta_files}, ...
    'ratings', ratings(:), 'image_ids', image_ids(:), ...
    'chunks', chunks(:));
end

function keys = make_trial_pair_keys(image_ids, chunks, num_images)
n = numel(image_ids);
[i, j] = find(triu(true(n), 1));
between_run = chunks(i) ~= chunks(j);
different_image = image_ids(i) ~= image_ids(j);
i = i(between_run & different_image);
j = j(between_run & different_image);
keys = encode_pair_keys(image_ids(i), image_ids(j), num_images);
end

function [trial_i, trial_j, pair_group] = select_common_trial_pairs( ...
        image_ids, chunks, common_keys, num_images)
n = numel(image_ids);
[i, j] = find(triu(true(n), 1));
keep = chunks(i) ~= chunks(j) & image_ids(i) ~= image_ids(j);
i = i(keep);
j = j(keep);
keys = encode_pair_keys(image_ids(i), image_ids(j), num_images);
[is_common, pair_group] = ismember(keys, common_keys);
trial_i = i(is_common);
trial_j = j(is_common);
pair_group = pair_group(is_common);
assert(numel(unique(pair_group)) == numel(common_keys), ...
    'A common image pair could not be recovered from trial pairs.')
end

function keys = encode_pair_keys(image_1, image_2, num_images)
lo = min(double(image_1), double(image_2));
hi = max(double(image_1), double(image_2));
keys = uint32((lo - 1) * num_images + hi);
end

function [image_1, image_2] = decode_pair_keys(keys, num_images)
keys_double = double(keys);
image_1 = floor((keys_double - 1) / num_images) + 1;
image_2 = keys_double - (image_1 - 1) * num_images;
image_1 = uint16(image_1);
image_2 = uint16(image_2);
end

function d = model_pair_distances(features, image_1, image_2)
% Compute only requested correlation distances without a full image DSM.
x = double(features(double(image_1), :));
y = double(features(double(image_2), :));
x = x - mean(x, 2);
y = y - mean(y, 2);
denominator = sqrt(sum(x.^2, 2) .* sum(y.^2, 2));
assert(all(denominator > 0), 'A model feature vector is constant.')
d = 1 - sum(x .* y, 2) ./ denominator;
end

function ranked = rank_columns(values)
ranked = NaN(size(values));
for c = 1:size(values, 2)
    ranked(:,c) = tiedrank(values(:,c));
end
end

function rho = spearman_partial(brain, target, nuisance)
% Matches cosmo_target_dsm_corr_measure with type='Spearman' and
% regress_dsm: rank first, regress nuisance plus intercept, then Pearson.
ranked = rank_columns([brain(:), target(:), nuisance(:)]);
design = [ranked(:,3), ones(size(ranked,1), 1)];
residuals = ranked(:,1:2) - design * (design \ ranked(:,1:2));
rho = corr(residuals(:,1), residuals(:,2));
end

function combined = fisher_average(left, right)
limit = 1 - 1e-12;
left = max(min(left, limit), -limit);
right = max(min(right, limit), -limit);
combined = tanh((atanh(left) + atanh(right)) / 2);
end

function table_out = make_unilateral_table(roi_manifest, subjects, ...
        upper, lower, model_names, model_rho)
num_rois = height(roi_manifest);
num_subjects = numel(subjects);
num_models = numel(model_names);
rows = num_rois * num_subjects * num_models;
subject_col = strings(rows,1);
roi_col = strings(rows,1);
hemisphere_col = strings(rows,1);
model_col = strings(rows,1);
rho_col = NaN(rows,1);
lower_col = NaN(rows,1);
upper_col = NaN(rows,1);
k = 0;
for m = 1:num_models
    for s = 1:num_subjects
        idx = k + (1:num_rois);
        subject_col(idx) = string(subjects{s});
        roi_col(idx) = roi_manifest.roi;
        hemisphere_col(idx) = roi_manifest.hemisphere;
        model_col(idx) = model_names(m);
        rho_col(idx) = model_rho(:,s,m);
        lower_col(idx) = lower(:,s,m);
        upper_col(idx) = upper(:,s,m);
        k = k + num_rois;
    end
end
table_out = table(subject_col, roi_col, hemisphere_col, model_col, ...
    rho_col, lower_col, upper_col, 'VariableNames', ...
    {'subject','roi','hemisphere','model','model_rho', ...
    'noise_ceiling_lower','noise_ceiling_upper'});
end

function [manifest, left_rows, right_rows] = make_bilateral_manifest(roi_manifest)
base = regexprep(roi_manifest.roi, '_(L|R)$', '');
base_names = unique(base, 'stable');
num_bilateral = numel(base_names);
left_rows = zeros(num_bilateral,1);
right_rows = zeros(num_bilateral,1);
family = strings(num_bilateral,1);
stage = zeros(num_bilateral,1);
for k = 1:num_bilateral
    left = find(base == base_names(k) & roi_manifest.hemisphere == "L");
    right = find(base == base_names(k) & roi_manifest.hemisphere == "R");
    assert(isscalar(left) && isscalar(right), ...
        'ROI %s does not have exactly one L/R pair.', base_names(k))
    left_rows(k) = left;
    right_rows(k) = right;
    assert(roi_manifest.family(left) == roi_manifest.family(right) && ...
        roi_manifest.stage(left) == roi_manifest.stage(right), ...
        'Metadata mismatch between hemispheres for %s.', base_names(k))
    family(k) = roi_manifest.family(left);
    stage(k) = roi_manifest.stage(left);
end
manifest = table((1:num_bilateral)', base_names, family, stage, ...
    roi_manifest.roi(left_rows), roi_manifest.roi(right_rows), ...
    'VariableNames', {'bilateral_roi_index','roi','family','stage', ...
    'left_roi','right_roi'});
end

function summary = make_bilateral_summary(manifest, model_names, ...
        model_rho, lower_subject, upper_subject, num_pairs)
num_rois = height(manifest);
num_models = numel(model_names);
summary = repmat(manifest, num_models, 1);
summary.model = repelem(model_names, num_rois);
summary = summary(:, [1:4, end, 5:6]);
summary.n_subjects = zeros(height(summary),1);
summary.n_common_pairs = repmat(num_pairs, height(summary),1);
summary.mean_rho = NaN(height(summary),1);
summary.sem_rho = NaN(height(summary),1);
summary.mean_fisher_z = NaN(height(summary),1);
summary.noise_ceiling_lower = NaN(height(summary),1);
summary.noise_ceiling_upper = NaN(height(summary),1);
summary.fraction_of_lower_ceiling = NaN(height(summary),1);
summary.fraction_of_upper_ceiling = NaN(height(summary),1);
summary.percent_of_lower_ceiling = NaN(height(summary),1);
summary.percent_of_upper_ceiling = NaN(height(summary),1);

for m = 1:num_models
    rows = (m-1)*num_rois + (1:num_rois);
    values = model_rho(:,:,m);
    mean_lower = mean(lower_subject(:,:,m),2);
    mean_upper = mean(upper_subject(:,:,m),2);
    summary.n_subjects(rows) = sum(isfinite(values),2);
    summary.mean_rho(rows) = mean(values,2,'omitnan');
    summary.sem_rho(rows) = std(values,0,2,'omitnan') ./ ...
        sqrt(summary.n_subjects(rows));
    summary.mean_fisher_z(rows) = mean(atanh(max(min(values, ...
        1-1e-12),-1+1e-12)),2,'omitnan');
    summary.noise_ceiling_lower(rows) = mean_lower;
    summary.noise_ceiling_upper(rows) = mean_upper;
    valid_lower = mean_lower > 0;
    valid_upper = mean_upper > 0;
    summary.fraction_of_lower_ceiling(rows(valid_lower)) = ...
        summary.mean_rho(rows(valid_lower)) ./ mean_lower(valid_lower);
    summary.fraction_of_upper_ceiling(rows(valid_upper)) = ...
        summary.mean_rho(rows(valid_upper)) ./ mean_upper(valid_upper);
    summary.percent_of_lower_ceiling(rows(valid_lower)) = ...
        100 * summary.fraction_of_lower_ceiling(rows(valid_lower));
    summary.percent_of_upper_ceiling(rows(valid_upper)) = ...
        100 * summary.fraction_of_upper_ceiling(rows(valid_upper));
end
end

function out = make_subject_table(manifest, subjects, model_names, ...
        model_rho, lower, upper)
num_rois = height(manifest);
num_subjects = numel(subjects);
num_models = numel(model_names);
n = num_rois * num_subjects * num_models;
subject = strings(n,1);
roi = strings(n,1);
model = strings(n,1);
rho = NaN(n,1);
lower_col = NaN(n,1);
upper_col = NaN(n,1);
k = 0;
for m = 1:num_models
    for s = 1:num_subjects
        idx = k + (1:num_rois);
        subject(idx) = string(subjects{s});
        roi(idx) = manifest.roi;
        model(idx) = model_names(m);
        rho(idx) = model_rho(:,s,m);
        lower_col(idx) = lower(:,s,m);
        upper_col(idx) = upper(:,s,m);
        k = k + num_rois;
    end
end
fraction_lower = rho ./ lower_col;
fraction_upper = rho ./ upper_col;
fraction_lower(lower_col <= 0) = NaN;
fraction_upper(upper_col <= 0) = NaN;
out = table(subject, roi, model, rho, lower_col, upper_col, ...
    fraction_lower, fraction_upper, 100*fraction_lower, ...
    100*fraction_upper, 'VariableNames', {'subject','roi','model', ...
    'model_rho','noise_ceiling_lower','noise_ceiling_upper', ...
    'fraction_of_lower_ceiling','fraction_of_upper_ceiling', ...
    'percent_of_lower_ceiling','percent_of_upper_ceiling'});
end

function write_manuscript_markdown(filename, results, model_names, ...
        num_subjects, num_pairs)
fid = fopen(filename, 'w');
assert(fid >= 0, 'Cannot create %s.', filename)
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '# ROI RSA relative to the noise ceiling\n\n');
fprintf(fid, ['Neural RDMs were rank-transformed and the upper and lower ', ...
    'noise-ceiling bounds were estimated following Nili et al. (2014). ', ...
    'The upper bound used the group-mean RDM including the target ', ...
    'participant; the lower bound used a leave-one-participant-out ', ...
    'group-mean RDM. The analysis included N = %d participants and %d ', ...
    'image pairs that were between-run pairs in every participant. ', ...
    'Left- and right-hemisphere correlations were Fisher-transformed, ', ...
    'averaged within participant, and transformed back to rho.\n\n'], ...
    num_subjects, num_pairs);
fprintf(fid, ['The primary normalized value below is the group-mean ', ...
    'Spearman correlation divided by the upper noise-ceiling bound. ', ...
    'The lower-bound normalization is also reported because the cited ', ...
    'method defines a ceiling interval rather than a single value. For ', ...
    'CLIP_partialCONV, the ranked ConvNeXt RDM was first regressed from ', ...
    'each neural RDM, so its ceiling and model fit are defined in the ', ...
    'same nuisance-residualized representational space.\n\n']);

for m = 1:numel(model_names)
    rows = results.model == model_names(m);
    current = results(rows,:);
    fprintf(fid, '## %s\n\n', char(model_names(m)));
    fprintf(fid, ['| ROI | Mean rho | Noise ceiling [lower, upper] | ', ...
        '%% lower | %% upper |\n']);
    fprintf(fid, '|---|---:|---:|---:|---:|\n');
    for r = 1:height(current)
        fprintf(fid, '| %s | %.4f | [%.4f, %.4f] | %.1f | %.1f |\n', ...
            char(current.roi(r)), current.mean_rho(r), ...
            current.noise_ceiling_lower(r), ...
            current.noise_ceiling_upper(r), ...
            current.percent_of_lower_ceiling(r), ...
            current.percent_of_upper_ceiling(r));
    end
    valid = isfinite(current.percent_of_upper_ceiling);
    fprintf(fid, ['\nAcross bilateral ROIs, performance corresponded to ', ...
        'a median of %.1f%% of the upper noise ceiling ', ...
        '(range %.1f–%.1f%%).\n\n'], ...
        median(current.percent_of_upper_ceiling(valid)), ...
        min(current.percent_of_upper_ceiling(valid)), ...
        max(current.percent_of_upper_ceiling(valid)));
end
end

function assert_same_geometry(reference_header, other_header, other_file)
same_dimensions = isequal(reference_header.dim, other_header.dim);
same_affine = max(abs(reference_header.mat(:) - ...
    other_header.mat(:))) < 1e-4;
assert(same_dimensions && same_affine, ...
    'ROI geometry does not match the subject mask: %s', other_file)
end
