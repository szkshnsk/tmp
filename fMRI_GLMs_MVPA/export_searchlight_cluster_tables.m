function export_searchlight_cluster_tables
% Export publication-ready cluster/peak data for selected searchlight RFX maps.
%
% The extraction matches the SPM results-table convention used in the
% manuscript: voxel-level FWE p < .05, k = 10; up to three local maxima
% per cluster, separated by more than 8 mm. Peak p values are voxel-level
% FWE corrected. Anatomical labels are queried from xjView's AAL3v1 atlas.

script_dir = fileparts(mfilename('fullpath'));
output_dir = fullfile(fileparts(script_dir), 'manuscripts', ...
    'NatureHumanBehavior', 'cluster_table_sources');
if ~isfolder(output_dir), mkdir(output_dir); end

analyses = struct( ...
    'key', {'CLIP', 'CONV_LayerNorm', 'CLIP_unique', 'CONV_unique', ...
        'CLIP_minus_CONV'}, ...
    'rfx_dir', { ...
        fullfile(script_dir, 'glm_000_mvpa', 'rsa_001_CLIP', '1'), ...
        fullfile(script_dir, 'glm_000_mvpa', 'rsa_001_CONV', '1'), ...
        fullfile(script_dir, 'glm_000_mvpa', ...
            'rsa_006_CLIP_CONV_GLM', '1'), ...
        fullfile(script_dir, 'glm_000_mvpa', ...
            'rsa_006_CLIP_CONV_GLM', '2'), ...
        fullfile(script_dir, 'glm_000_mvpa', ...
            'rsa_006_CLIP_CONV_GLM', '3')});

aal_database_file = fullfile(fileparts(which('spm')), 'toolbox', ...
    'xjview', 'TDdatabase.mat');
assert(isfile(aal_database_file), ...
    'xjView AAL3 database not found: %s', aal_database_file)
atlas_data = load(aal_database_file, 'DB');
aal3 = atlas_data.DB{end};

for analysis_index = 1:numel(analyses)
    result = extract_one_analysis(analyses(analysis_index).rfx_dir, aal3);
    output_file = fullfile(output_dir, ...
        ['cluster_peaks_', analyses(analysis_index).key, '.csv']);
    writetable(result, output_file);
    fprintf('Saved %s (%d rows)\n', output_file, height(result))
end

end


function result = extract_one_analysis(rfx_dir, aal3)

spm_file = fullfile(rfx_dir, 'SPM.mat');
thresholded_file = fullfile(rfx_dir, ...
    'spmT_0001_voxelFWE_p05_k10.nii');
assert(isfile(spm_file), 'SPM.mat not found: %s', spm_file)
assert(isfile(thresholded_file), ...
    'Thresholded map not found: %s', thresholded_file)

loaded = load(spm_file, 'SPM');
SPM = loaded.SPM;
V = spm_vol(thresholded_file);
Y = spm_read_vols(V);
voxel_indices = find(isfinite(Y) & Y > 0);
if isempty(voxel_indices)
    result = empty_result_table();
    return
end

[i, j, k] = ind2sub(V.dim, voxel_indices);
XYZ = [i'; j'; k'];
Z = Y(voxel_indices)';
[N, local_Z, local_XYZ, cluster_id] = spm_max(Z, XYZ);
XYZmm = V.mat(1:3,:) * [local_XYZ; ones(1, size(local_XYZ, 2))];

df = [SPM.xCon(1).eidf, SPM.xX.erdf];
R = full(SPM.xVol.R);
S = SPM.xVol.S;
num_maxima = 3;
minimum_distance_mm = 8;

cluster_column = [];
region_column = strings(0,1);
aal3_label_column = strings(0,1);
x_column = [];
y_column = [];
z_column = [];
t_column = [];
p_fwe_column = [];
voxels_column = [];
is_primary_column = [];

cluster_number = 0;
while any(isfinite(local_Z))
    [~, primary_index] = max(local_Z);
    members = find(cluster_id == cluster_id(primary_index));
    [~, order] = sort(local_Z(members), 'descend');
    sorted_members = members(order);

    selected = primary_index;
    for candidate_index = sorted_members(:)'
        distances = sqrt(sum((XYZmm(:,selected) - ...
            XYZmm(:,candidate_index)) .^ 2, 1));
        if all(distances > minimum_distance_mm) && ...
                numel(selected) < num_maxima
            selected(end+1) = candidate_index; %#ok<AGROW>
        end
    end

    cluster_number = cluster_number + 1;
    for peak_index = 1:numel(selected)
        local_index = selected(peak_index);
        coordinate = XYZmm(:,local_index)';
        raw_label = query_aal3(coordinate, aal3, 2.5);
        region = format_aal3_label(raw_label);
        p_fwe = spm_P(1, 0, local_Z(local_index), df, 'T', ...
            R, 1, S);

        cluster_column(end+1,1) = cluster_number; %#ok<AGROW>
        region_column(end+1,1) = region; %#ok<AGROW>
        aal3_label_column(end+1,1) = raw_label; %#ok<AGROW>
        x_column(end+1,1) = coordinate(1); %#ok<AGROW>
        y_column(end+1,1) = coordinate(2); %#ok<AGROW>
        z_column(end+1,1) = coordinate(3); %#ok<AGROW>
        t_column(end+1,1) = local_Z(local_index); %#ok<AGROW>
        p_fwe_column(end+1,1) = p_fwe; %#ok<AGROW>
        is_primary_column(end+1,1) = peak_index == 1; %#ok<AGROW>
        if peak_index == 1
            voxels_column(end+1,1) = N(local_index); %#ok<AGROW>
        else
            voxels_column(end+1,1) = NaN; %#ok<AGROW>
        end
    end
    local_Z(members) = NaN;
end

result = table(cluster_column, region_column, aal3_label_column, ...
    x_column, y_column, z_column, t_column, p_fwe_column, ...
    voxels_column, is_primary_column, ...
    'VariableNames', {'cluster','region','aal3_label','x','y','z', ...
    't_statistic','pFWE_peak','voxels','is_primary_peak'});

end


function label = query_aal3(mni, aal3, maximum_distance_mm)

atlas_affine = [2 0 0 -92; 0 2 0 -128; 0 0 2 -74; 0 0 0 1];
center = round(([mni, 1] / atlas_affine'));
center = center(1:3);

% Match xjView's AAL3 query: the peak coordinate is first mapped to the
% nearest 2-mm atlas voxel. If that voxel is labelled, this is the label at
% the peak coordinate. The distance-limited search below is used only when
% the peak voxel itself is unlabelled.
if all(center >= 1) && all(center <= size(aal3.mnilist))
    center_value = aal3.mnilist(center(1), center(2), center(3));
    if center_value > 0
        label = string(aal3.anatomy{center_value});
        return
    end
end

best_distance = Inf;
best_value = 0;
for dx = -1:1
    for dy = -1:1
        for dz = -1:1
            voxel = center + [dx dy dz];
            if any(voxel < 1) || any(voxel > size(aal3.mnilist))
                continue
            end
            value = aal3.mnilist(voxel(1), voxel(2), voxel(3));
            if value == 0
                continue
            end
            atlas_mni = atlas_affine * [voxel(:); 1];
            distance = norm(atlas_mni(1:3)' - mni);
            if distance < best_distance
                best_distance = distance;
                best_value = value;
            end
        end
    end
end

if best_value > 0 && best_distance <= maximum_distance_mm
    label = string(aal3.anatomy{best_value});
else
    label = "Unlabeled";
end

end


function label = format_aal3_label(raw_label)

raw_label = string(raw_label);
if raw_label == "Unlabeled"
    label = raw_label;
    return
end

side = "";
if endsWith(raw_label, "_L")
    side = "Left ";
    raw_label = extractBefore(raw_label, strlength(raw_label) - 1);
elseif endsWith(raw_label, "_R")
    side = "Right ";
    raw_label = extractBefore(raw_label, strlength(raw_label) - 1);
end

names = containers.Map( ...
    {'Precentral','Frontal_Sup_2','Frontal_Mid_2', ...
    'Frontal_Inf_Oper','Frontal_Inf_Tri','Frontal_Inf_Orb_2', ...
    'Postcentral','Parietal_Sup','Parietal_Inf','SupraMarginal', ...
    'Angular','Precuneus','Cuneus','Calcarine','Lingual', ...
    'Occipital_Sup','Occipital_Mid','Occipital_Inf','Fusiform', ...
    'ParaHippocampal','Temporal_Sup','Temporal_Mid','Temporal_Inf', ...
    'Temporal_Pole_Sup','Temporal_Pole_Mid','Hippocampus', ...
    'Cingulate_Ant','Cingulate_Mid','Cingulate_Post', ...
    'Insula','Olfactory','Rectus'}, ...
    {'precentral gyrus','superior frontal gyrus', ...
    'middle frontal gyrus','inferior frontal gyrus, opercular part', ...
    'inferior frontal gyrus, triangular part', ...
    'inferior frontal gyrus, orbital part','postcentral gyrus', ...
    'superior parietal lobule','inferior parietal lobule', ...
    'supramarginal gyrus','angular gyrus','precuneus','cuneus', ...
    'calcarine cortex','lingual gyrus','superior occipital gyrus', ...
    'middle occipital gyrus','inferior occipital gyrus', ...
    'fusiform gyrus','parahippocampal gyrus','superior temporal gyrus', ...
    'middle temporal gyrus','inferior temporal gyrus', ...
    'superior temporal pole','middle temporal pole','hippocampus', ...
    'anterior cingulate cortex','middle cingulate cortex', ...
    'posterior cingulate cortex','insula','olfactory cortex', ...
    'gyrus rectus'});

key = char(raw_label);
if isKey(names, key)
    region_name = string(names(key));
else
    region_name = lower(strrep(raw_label, '_', ' '));
end
label = side + region_name;

end


function result = empty_result_table

result = table('Size', [0 10], ...
    'VariableTypes', {'double','string','string','double','double', ...
    'double','double','double','double','logical'}, ...
    'VariableNames', {'cluster','region','aal3_label','x','y','z', ...
    't_statistic','pFWE_peak','voxels','is_primary_peak'});

end
