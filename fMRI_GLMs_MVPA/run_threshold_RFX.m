function threshold_manifest = run_threshold_RFX(group_analysis_dir, ...
    extent_threshold_voxels)
% Export thresholded SPM{t} maps from one completed RFX analysis.
%
% Inference is voxel-level family-wise-error corrected p < 0.05. The extent
% threshold defaults to k = 10 voxels and is an additional display filter;
% it is not cluster-level inference. Every T contrast in each numbered RFX
% model directory is exported as:
%   spmT_NNNN_voxelFWE_p05_k10.nii

% The function uses RFX_layer_manifest.csv, RFX_regressor_manifest.csv, or
% RFX_effect_manifest.csv to resolve numbered model directories and writes
% a threshold manifest in the group analysis directory.

voxel_fwe_p = 0.05;
original_working_directory = pwd;
restore_working_directory = onCleanup( ...
    @() cd(original_working_directory));
if nargin < 2 || isempty(extent_threshold_voxels)
    extent_threshold_voxels = 10;
end

validateattributes(extent_threshold_voxels, {'numeric'}, ...
    {'scalar','integer','nonnegative','finite'}, mfilename, ...
    'extent_threshold_voxels')
assert(isfolder(group_analysis_dir), ...
    'Group analysis directory not found: %s', group_analysis_dir)
assert(exist('spm', 'file') == 2, 'SPM is not on the MATLAB path.')
assert(exist('spm_jobman', 'file') == 2, ...
    'SPM job manager is not on the MATLAB path.')

spm('Defaults', 'fMRI');
spm_jobman('initcfg');

[model_indices, model_labels, model_dirs] = ...
    read_group_model_manifest(group_analysis_dir);
output_tag = sprintf('voxelFWE_p05_k%d', extent_threshold_voxels);
threshold_manifest = table();

for model_row = 1:numel(model_indices)
    model_index = model_indices(model_row);
    model_label = model_labels(model_row);
    model_dir = char(model_dirs(model_row));
    spm_mat_file = fullfile(model_dir, 'SPM.mat');
    assert(isfile(spm_mat_file), 'SPM.mat not found: %s', spm_mat_file)

    loaded = load(spm_mat_file, 'SPM');
    SPM = loaded.SPM;
    assert(isfield(SPM, 'xX') && isfield(SPM.xX, 'erdf') && ...
        SPM.xX.erdf > 0, 'RFX model is not estimated: %s', spm_mat_file)
    assert(isfield(SPM, 'xCon') && ~isempty(SPM.xCon), ...
        'No contrasts found in %s', spm_mat_file)

    for contrast_index = 1:numel(SPM.xCon)
        assert(strcmpi(SPM.xCon(contrast_index).STAT, 'T'), ...
            'Contrast %d is not a T contrast in %s', ...
            contrast_index, spm_mat_file)

        output_file = fullfile(model_dir, sprintf( ...
            'spmT_%04d_%s.nii', contrast_index, output_tag));
        if isfile(output_file)
            delete(output_file);
        end

        clear matlabbatch
        matlabbatch{1}.spm.stats.results.spmmat = {spm_mat_file};
        matlabbatch{1}.spm.stats.results.conspec.titlestr = '';
        matlabbatch{1}.spm.stats.results.conspec.contrasts = contrast_index;
        matlabbatch{1}.spm.stats.results.conspec.threshdesc = 'FWE';
        matlabbatch{1}.spm.stats.results.conspec.thresh = voxel_fwe_p;
        matlabbatch{1}.spm.stats.results.conspec.extent = ...
            extent_threshold_voxels;
        matlabbatch{1}.spm.stats.results.conspec.conjunction = 1;
        matlabbatch{1}.spm.stats.results.conspec.mask.none = 1;
        matlabbatch{1}.spm.stats.results.units = 1;
        matlabbatch{1}.spm.stats.results.export{1}.tspm.basename = output_tag;

        fprintf(['Thresholding %s / model %d (%s) / contrast %d: ', ...
            'voxel-level FWE p < %.2f, k = %d\n'], ...
            group_analysis_dir, model_index, model_label, contrast_index, ...
            voxel_fwe_p, extent_threshold_voxels)
        job_output = spm_jobman('run', matlabbatch);
        assert(isfile(output_file), ...
            'Thresholded image was not created: %s', output_file)

        image_header = spm_vol(output_file);
        image_data = spm_read_vols(image_header);
        surviving_voxels = nnz(isfinite(image_data) & image_data > 0);
        xSPM = job_output{1}.xSPMvar;
        if numel(xSPM) > 1, xSPM = xSPM(1); end

        contrast_name = string(SPM.xCon(contrast_index).name);
        direction = infer_direction(contrast_name, contrast_index);
        row = table(model_index, model_label, contrast_index, ...
            contrast_name, direction, "voxel-level FWE", voxel_fwe_p, ...
            extent_threshold_voxels, xSPM.u, surviving_voxels, ...
            string(output_file), ...
            'VariableNames', {'model_index','model_label', ...
            'contrast_index','contrast_name','direction','threshold_type', ...
            'p_threshold','extent_threshold_voxels','critical_t', ...
            'surviving_voxels','output_file'});
        threshold_manifest = [threshold_manifest; row]; %#ok<AGROW>
    end
end

manifest_file = fullfile(group_analysis_dir, ...
    [output_tag, '_manifest.csv']);
writetable(threshold_manifest, manifest_file);
fprintf('Threshold manifest: %s\n', manifest_file)

end

function [model_indices, model_labels, model_dirs] = ...
    read_group_model_manifest(group_analysis_dir)

layer_manifest = fullfile(group_analysis_dir, 'RFX_layer_manifest.csv');
regressor_manifest = fullfile(group_analysis_dir, ...
    'RFX_regressor_manifest.csv');
effect_manifest = fullfile(group_analysis_dir, 'RFX_effect_manifest.csv');

if isfile(layer_manifest)
    manifest = readtable(layer_manifest, 'TextType', 'string', ...
        'Delimiter', ',', 'VariableNamingRule', 'preserve');
    required = {'layer_index','layer_name','group_output_dir'};
    assert(all(ismember(required, manifest.Properties.VariableNames)), ...
        'Invalid RFX manifest: %s', layer_manifest)
    model_indices = manifest.layer_index;
    model_labels = manifest.layer_name;
    model_dirs = manifest.group_output_dir;
elseif isfile(regressor_manifest)
    manifest = readtable(regressor_manifest, 'TextType', 'string', ...
        'Delimiter', ',', 'VariableNamingRule', 'preserve');
    required = {'regressor_index','regressor_name','group_output_dir'};
    assert(all(ismember(required, manifest.Properties.VariableNames)), ...
        'Invalid RFX manifest: %s', regressor_manifest)
    model_indices = manifest.regressor_index;
    model_labels = manifest.regressor_name;
    model_dirs = manifest.group_output_dir;
elseif isfile(effect_manifest)
    manifest = readtable(effect_manifest, 'TextType', 'string', ...
        'Delimiter', ',', 'VariableNamingRule', 'preserve');
    required = {'effect_index','effect_name','group_output_dir'};
    assert(all(ismember(required, manifest.Properties.VariableNames)), ...
        'Invalid RFX manifest: %s', effect_manifest)
    model_indices = manifest.effect_index;
    model_labels = manifest.effect_name;
    model_dirs = manifest.group_output_dir;
else
    error('No RFX layer, regressor, or effect manifest found in %s', ...
        group_analysis_dir)
end

model_indices = double(model_indices(:));
model_labels = string(model_labels(:));
model_dirs = string(model_dirs(:));
assert(numel(unique(model_indices)) == numel(model_indices), ...
    'Duplicate model indices in the RFX manifest.')

for row = 1:numel(model_dirs)
    if ~isfolder(model_dirs(row))
        fallback_dir = fullfile(group_analysis_dir, ...
            num2str(model_indices(row)));
        assert(isfolder(fallback_dir), ...
            'RFX model directory not found: %s', model_dirs(row))
        model_dirs(row) = string(fallback_dir);
    end
end

end

function direction = infer_direction(contrast_name, contrast_index)

if contains(contrast_name, '< 0')
    direction = "negative";
elseif contains(contrast_name, '> 0')
    direction = "positive";
elseif contrast_index == 1
    direction = "positive";
elseif contrast_index == 2
    direction = "negative";
else
    direction = "unspecified";
end

end
