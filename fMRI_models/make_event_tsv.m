function make_event_tsv
%%
clear all; close all; clc;
subs_list = {'001','002','003','004','005','006','007','008','009','010',...
    '011','012','013','014','015','016','017','018','019','020',...
    '021','022','023','024','025','026','027','028','029','030','031'}; % 被験者リスト
subs_list = {'001','002','003'}; % 被験者リスト
num_sess = 3;
num_run_tmp = 4; % Runの数

for i = 1:length(subs_list)

    sub = subs_list{i};
    disp(['********** ',sub, ' **********'])

    cnt = 0;
    for s = 1:num_sess

        %%%%% 一部の欠損データを処理 %%%%%
        if isequal(sub,'016') && isequal(s,3), num_run = 2;
        else num_run = num_run_tmp;
        end

        for r = 1:num_run

            cnt = cnt + 1; % Run番号の更新

            % 行動データの読み込み
            file_tmp = ['/Users/shinsuke/Library/CloudStorage/Dropbox/p24_FoodMRI/data_behav/sub_',sub,'/sub_',sub,'_run_',num2str(cnt),'.csv'];
            data_tmp = readtable(file_tmp); disp(file_tmp)
            num_trial = size(data_tmp,1); %disp(num_trial)

            %%%%%%%%%%%%%%%% データ整理: onset duration trial_type trial_id stim_id rating
            onset = []; duration = []; trial_id = []; trial_type = cell(0,1);
            image_id = []; rating_value = []; pmod_confounds = [];
            for t = 1:num_trial

                data_tmp_tmp = data_tmp(t,:);

                % Parametric modulations
                image_id_tmp = data_tmp_tmp.ImageName;
                rating_value_tmp = data_tmp_tmp.RatingValue;
                pmod_confounds_tmp = [data_tmp_tmp.image_R, data_tmp_tmp.image_G, data_tmp_tmp.image_B,...
                    data_tmp_tmp.image_N1, data_tmp_tmp.image_N2, data_tmp_tmp.image_N3, data_tmp_tmp.image_N4];

                if rating_value_tmp == 0 %%%%% MISS trials

                    onset_tmp = data_tmp_tmp.image;
                    duration_tmp = data_tmp_tmp.rating - data_tmp_tmp.image;
                    trial_type_tmp = 'miss';
                    onset = [onset; onset_tmp];
                    duration = [duration; duration_tmp];
                    trial_id = [trial_id; t];
                    trial_type(end+1,:) = {trial_type_tmp};
                    image_id = [image_id; image_id_tmp];
                    rating_value = [rating_value; rating_value_tmp];
                    pmod_confounds = [pmod_confounds; pmod_confounds_tmp];

                else %%%%% Non-miss trials

                    % Valuation
                    onset_tmp = data_tmp_tmp.image;
                    duration_tmp = data_tmp_tmp.question - data_tmp_tmp.image;
                    trial_type_tmp = 'valuation';
                    onset = [onset; onset_tmp];
                    duration = [duration; duration_tmp];
                    trial_id = [trial_id; t];
                    trial_type(end+1,:) = {trial_type_tmp};
                    image_id = [image_id; image_id_tmp];
                    rating_value = [rating_value; rating_value_tmp];
                    pmod_confounds = [pmod_confounds; pmod_confounds_tmp];

                    % Rating
                    onset_tmp = data_tmp_tmp.question;
                    duration_tmp = data_tmp_tmp.rating - data_tmp_tmp.question;
                    trial_type_tmp = 'rating';
                    onset = [onset; onset_tmp];
                    duration = [duration; duration_tmp];
                    trial_id = [trial_id; t];
                    trial_type(end+1,:) = {trial_type_tmp};
                    image_id = [image_id; image_id_tmp];
                    rating_value = [rating_value; rating_value_tmp];
                    pmod_confounds = [pmod_confounds; pmod_confounds_tmp];

                    % Response
                    onset_tmp = data_tmp_tmp.rating;
                    duration_tmp = 0;
                    trial_type_tmp = 'response';
                    onset = [onset; onset_tmp];
                    duration = [duration; duration_tmp];
                    trial_id = [trial_id; t];
                    trial_type(end+1,:) = {trial_type_tmp};
                    image_id = [image_id; image_id_tmp];
                    rating_value = [rating_value; rating_value_tmp];
                    pmod_confounds = [pmod_confounds; pmod_confounds_tmp];

                    % Feedback
                    onset_tmp = data_tmp_tmp.rating;
                    duration_tmp = 0.5;
                    trial_type_tmp = 'feedback';
                    onset = [onset; onset_tmp];
                    duration = [duration; duration_tmp];
                    trial_id = [trial_id; t];
                    trial_type(end+1,:) = {trial_type_tmp};
                    image_id = [image_id; image_id_tmp];
                    rating_value = [rating_value; rating_value_tmp];
                    pmod_confounds = [pmod_confounds; pmod_confounds_tmp];

                end

            end

            % Tableの作成
            red = pmod_confounds(:,1); green = pmod_confounds(:,2); blue = pmod_confounds(:,3);
            gram = pmod_confounds(:,4); protein = pmod_confounds(:,5); fat = pmod_confounds(:,6); carb = pmod_confounds(:,7);
            data_tmp_save = table(onset, duration, trial_id, trial_type, image_id, rating_value,...
                red, green, blue, gram, protein, fat, carb);
            disp(data_tmp_save)
            % Tableの保存
            fname_save = ['sub-',sub,'_ses-0',num2str(s),'_task-food_run-0',num2str(r),'_events.tsv']; disp(fname_save)
            writetable(data_tmp_save, fname_save, "FileType", "text", "Delimiter", "\t");

        end

    end

end
